import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.profiler import profile, record_function, ProfilerActivity


def float_factorial(n: int) -> float:
    return float(torch.exp(torch.lgamma(torch.tensor(n + 1, dtype=torch.float64))).item())


def savgol_coeffs_torch(
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    pos: int = None,
    use: str = "conv",
    dtype=torch.float64,
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    Returns: 1D tensor of shape (window_length,)
    """
    if polyorder >= window_length:
        raise ValueError("polyorder must be less than window_length.")

    halflen, rem = divmod(window_length, 2)
    if pos is None:
        pos = halflen - 0.5 if rem == 0 else halflen

    if not (0 <= pos < window_length):
        raise ValueError("pos must be nonnegative and less than window_length.")

    if use not in ['conv', 'dot']:
        raise ValueError("`use` must be 'conv' or 'dot'")

    # x: positions in window relative to pos
    x = torch.arange(window_length, dtype=dtype, device=device) - pos
    order = torch.arange(polyorder + 1, device=device, dtype=dtype).unsqueeze(1)
    A = x.unsqueeze(0) ** order  # Shape: (polyorder+1, window_length)

    # Solve (A @ A.T) c = b, where b[deriv] = factorial
    ATA = A @ A.T  # shape: (polyorder+1, polyorder+1)
    b = torch.zeros(polyorder + 1, dtype=dtype, device=device)
    b[deriv] = float_factorial(deriv) / (delta ** deriv)

    poly_coeffs = torch.linalg.solve(ATA, b)  # shape: (polyorder+1,)

    # Compute filter coefficients: dot product of poly_coeffs and A -> shape: (window_length,)
    coeffs = torch.mv(A.T, poly_coeffs)

    if use == 'conv':
        coeffs = torch.flip(coeffs, dims=[0])

    return coeffs


def _polyder(p: torch.Tensor, m: int) -> torch.Tensor:
    if m == 0:
        return p.clone()
    n = p.shape[0]
    if n <= m:
        return torch.zeros((1,) + p.shape[1:], dtype=p.dtype, device=p.device)
    dp = p[:-m].clone()
    for k in range(m):
        rng = torch.arange(n - k - 1, m - k - 1, -1, device=p.device, dtype=p.dtype)
        reshape_shape = (n - m,) + (1,) * (p.ndim - 1)
        dp *= rng.reshape(reshape_shape)
    return dp


def _fit_edge(x, window_start, window_stop, interp_start, interp_stop,
              axis, polyorder, deriv, delta, y):
    def axis_slice(tensor, start, stop, axis):
        # Slices tensor along axis from start to stop
        idx = [slice(None)] * tensor.ndim
        idx[axis] = slice(start, stop)
        return tensor[tuple(idx)]

    x_edge = axis_slice(x, window_start, window_stop, axis)

    # Move the axis to the front if needed
    if axis == 0 or axis == -x.ndim:
        xx_edge = x_edge
        swapped = False
    else:
        xx_edge = x_edge.swapaxes(axis, 0)
        swapped = True

    # Reshape to (window_length, -1)
    xx_edge = xx_edge.reshape(xx_edge.shape[0], -1)

    # Prepare x positions for polynomial fitting
    t = torch.arange(0, window_stop - window_start, dtype=xx_edge.dtype, device=xx_edge.device)
    A = torch.vander(t, N=polyorder + 1, increasing=False)  # (window_len, polyorder+1)

    # Least squares fit: solve A @ coeffs = xx_edge
    coeffs = torch.linalg.lstsq(A, xx_edge).solution  # (polyorder+1, N)

    # Apply derivative if needed
    if deriv > 0:
        coeffs = _polyder(coeffs, deriv)

    # Evaluate interpolated values
    i = torch.arange(interp_start - window_start, interp_stop - window_start,
                     dtype=xx_edge.dtype, device=xx_edge.device)
    B = torch.vander(i, N=coeffs.shape[0], increasing=False)  # (interp_len, polyorder+1)
    values = B @ coeffs  # (interp_len, N)
    values = values / (delta ** deriv)

    # Reshape back to y's shape
    interp_len = interp_stop - interp_start
    shp = list(y.shape)
    shp[0], shp[axis] = shp[axis], shp[0]
    values = values.reshape(interp_len, *shp[1:])

    if swapped:
        values = values.swapaxes(0, axis)

    y_edge = axis_slice(y, interp_start, interp_stop, axis)
    y_edge.copy_(values)


def _fit_edges_polyfit(
    x: torch.Tensor,
    window_length: int,
    polyorder: int,
    deriv: int,
    delta: float,
    axis: int,
    y: torch.Tensor    
) -> None:
    halflen = window_length // 2
    # Fit left edge
    _fit_edge(x, 0, window_length, 0, halflen,
              axis, polyorder, deriv, delta, y)
    # Fit right edge
    n = x.shape[axis]
    _fit_edge(x, n - window_length, n, n - halflen, n,
              axis, polyorder, deriv, delta, y)


def savgol_filter(x: torch.Tensor,
                  window_length: int,
                  polyorder: int,
                  deriv: int = 0,
                  delta: float = 1.0,
                  axis: int = -1,
                  mode: str = 'interp',
                  cval: float = 0.0) -> torch.Tensor:
    """
    Apply a Savitzky-Golay filter to a torch tensor along a specified axis.

    Parameters same as scipy.signal.savgol_filter.
    Only mode='interp' is currently supported.

    Returns:
        Filtered tensor with same shape as input.
    """
    if mode != 'interp':
        raise NotImplementedError("Only mode='interp' is implemented in this torch version.")

    if x.dtype not in (torch.float32, torch.float64):
        x = x.to(torch.float64)

    # Prepare coefficients
    coeffs = savgol_coeffs_torch(window_length, polyorder, deriv=deriv, delta=delta, device=x.device, dtype=x.dtype)

    # Roll axis to dim 0
    x_rolled = x.transpose(axis, 0)
    orig_shape = x_rolled.shape
    x_flat = x_rolled.reshape(x_rolled.shape[0], -1)  # (L, N)

    # Padding to ensure center-aligned convolution for even and odd window
    if window_length % 2 == 0:
        pad_left = window_length // 2 - 1
        pad_right = window_length // 2
    else:
        pad_left = pad_right = window_length // 2

    coeffs = coeffs.flip(0).view(1, 1, -1)
    x_pad = F.pad(x_flat.T.unsqueeze(1), (pad_left, pad_right), mode='constant', value=0)
    y_flat = F.conv1d(x_pad, coeffs).squeeze(1).T
     
    y_rolled = y_flat.reshape(orig_shape)
    y = y_rolled.transpose(0, axis)

    # Fix edges
    _fit_edges_polyfit(x, window_length, polyorder, deriv, delta, axis, y)

    return y


def batch_savgol_filter(
    x: torch.Tensor,  # (B, N, T)
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    axis: int = -1,
) -> torch.Tensor:
    B, N, T = x.shape
    x_reshaped = x.reshape(-1, T)  # (B*N, T)
    y_reshaped = savgol_filter(x_reshaped, window_length, polyorder, deriv, delta, axis=-1)
    return y_reshaped.view(B, N, T)