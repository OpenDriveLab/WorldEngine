#   Heavily borrowed from:
#   https://github.com/autonomousvision/tuplan_garage (Apache License 2.0)
# & https://github.com/motional/nuplan-devkit (Apache License 2.0)

from typing import Optional

import numpy as np
import numpy.typing as npt
from scipy.signal import savgol_filter
from scipy.signal import savgol_coeffs
from motionrft.post_processing.evaluation.torch_savitzky_golay import savgol_filter as torch_savgol_filter
from motionrft.post_processing.evaluation.torch_savitzky_golay import batch_savgol_filter

import torch
import torch.nn.functional as F

from ..common.enum import StateIndex

# (1) ego_jerk_metric,
max_abs_mag_jerk = 8.37  # [m/s^3]

# (2) ego_lat_acceleration_metric
max_abs_lat_accel = 4.89  # [m/s^2]

# (3) ego_lon_acceleration_metric
max_lon_accel = 2.40  # [m/s^2]
min_lon_accel = -4.05

# (4) ego_yaw_acceleration_metric
max_abs_yaw_accel = 1.93  # [rad/s^2]

# (5) ego_lon_jerk_metric
max_abs_lon_jerk = 4.13  # [m/s^3]

# (6) ego_yaw_rate_metric
max_abs_yaw_rate = 0.95  # [rad/s]


def _extract_ego_acceleration(
    states: torch.tensor,  # (N, T, 11)
    acceleration_coordinate: str,
    decimals: int = 8,
    poly_order: int = 2,
    window_length: int = 8,
) -> torch.Tensor:
    """
    Extract acceleration of ego pose in simulation history over batch-dim
    :param states: array representation of ego state values
    :param acceleration_coordinate: string of axis to extract
    :param decimals: decimal precision, defaults to 8
    :param poly_order: polynomial order, defaults to 2
    :param window_length: window size for extraction, defaults to 8
    :raises ValueError: when coordinate not available
    :return: array containing acceleration values
    """

    B, N, T, n_states = states.shape
    if acceleration_coordinate == "x":
        acceleration: torch.Tensor = states[..., StateIndex.ACCELERATION_X]

    elif acceleration_coordinate == "y":
        acceleration: torch.Tensor = states[..., StateIndex.ACCELERATION_Y]

    elif acceleration_coordinate == "magnitude":        
        acceleration: torch.Tensor = torch.hypot(
            states[..., StateIndex.ACCELERATION_X],
            states[..., StateIndex.ACCELERATION_Y]
        )
    else:
        raise ValueError(
            f"acceleration_coordinate option: {acceleration_coordinate} not available. "
            f"Available options are: x, y or magnitude"
        )
        
    acceleration = batch_savgol_filter(
        x=acceleration,
        polyorder=poly_order,
        window_length=min(window_length, T),
        axis=-1,
    )
    acceleration = torch.round(acceleration * (10 ** decimals)) / (10 ** decimals)
    return acceleration


def _extract_ego_jerk(
    states: torch.Tensor,  # (N, T, 11)
    acceleration_coordinate: str,
    time_steps_s: torch.tensor,  # (T)
    decimals: int = 8,
    deriv_order: int = 1,
    poly_order: int = 2,
    window_length: int = 15,
) -> torch.Tensor:
    """
    Extract jerk of ego pose in simulation history over batch-dim
    :param states: array representation of ego state values
    :param acceleration_coordinate: string of axis to extract
    :param time_steps_s: time steps [s] of time dim
    :param decimals: decimal precision, defaults to 8
    :param deriv_order: order of derivative, defaults to 1
    :param poly_order: polynomial order, defaults to 2
    :param window_length: window size for extraction, defaults to 15
    :return: array containing jerk values
    """
    B, N, T, n_states = states.shape
    ego_acceleration = _extract_ego_acceleration(
        states, acceleration_coordinate=acceleration_coordinate
    )
    jerk = _approximate_derivatives(
        ego_acceleration,
        time_steps_s,
        deriv_order=deriv_order,
        poly_order=poly_order,
        window_length=min(window_length, T),
    )
    # jerk = np.round(jerk, decimals=decimals)
    jerk = torch.round(jerk * (10 ** decimals)) / (10 ** decimals)
    return jerk


def _extract_ego_yaw_rate(
    states: torch.tensor,  # (N, T, 11)
    time_steps_s: torch.tensor,  # (T)
    deriv_order: int = 1,
    poly_order: int = 2,
    decimals: int = 8,
    window_length: int = 15,
) -> torch.Tensor:
    """
    Extract yaw-rate of simulation history over batch-dim
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :param deriv_order: order of derivative, defaults to 1
    :param poly_order: polynomial order, defaults to 2
    :param decimals:  decimal precision, defaults to 8
    :param window_length: window size for extraction, defaults to 15
    :return: array containing ego's yaw rate
    """
    ego_headings = states[..., StateIndex.HEADING]
    ego_yaw_rate = _approximate_derivatives(
        _phase_unwrap(ego_headings),
        time_steps_s,
        deriv_order=deriv_order,
        poly_order=poly_order,
    )  # convert to seconds
    # ego_yaw_rate = np.round(ego_yaw_rate, decimals=decimals)
    ego_yaw_rate = torch.round(ego_yaw_rate * (10 ** decimals)) / (10 ** decimals)
    return ego_yaw_rate


def _phase_unwrap(headings: torch.Tensor) -> torch.Tensor:
    """
    headings: (N, T)
    Returns an array of heading angles equal mod 2 pi to the input heading angles,
    and such that the difference between successive output angles is less than or
    equal to pi radians in absolute value
    :param headings: An array of headings (radians)
    :return The phase-unwrapped equivalent headings.
    """
    # There are some jumps in the heading (e.g. from -np.pi to +np.pi) which causes approximation of yaw to be very large.
    # We want unwrapped[j] = headings[j] - 2*pi*adjustments[j] for some integer-valued adjustments making the absolute value of
    # unwrapped[j+1] - unwrapped[j] at most pi:
    # -pi <= headings[j+1] - headings[j] - 2*pi*(adjustments[j+1] - adjustments[j]) <= pi
    # -1/2 <= (headings[j+1] - headings[j])/(2*pi) - (adjustments[j+1] - adjustments[j]) <= 1/2
    # So adjustments[j+1] - adjustments[j] = round((headings[j+1] - headings[j]) / (2*pi)).
    two_pi = 2 * torch.pi

    # Compute discrete diffs between successive headings
    delta = torch.diff(headings, dim=-1)
    # Compute adjustments: round((delta) / (2 * pi))
    adj = torch.round(delta / two_pi)
    # Integrate adjustments: cumulative sum
    adjustments = torch.zeros_like(headings)
    adjustments[..., 1:] = torch.cumsum(adj, dim=-1)
    # Unwrap
    unwrapped = headings - two_pi * adjustments
    return unwrapped


def _approximate_derivatives(
    y: torch.Tensor,  # (B, N, T)
    x: torch.Tensor,  # (B, N, T)
    window_length: int = 5,
    poly_order: int = 2,
    deriv_order: int = 1,
    axis: int = -1,
) -> torch.Tensor:
    """
    Given two equal-length sequences y and x, compute an approximation to the n-th
    derivative of some function interpolating the (x, y) data points, and return its
    values at the x's.  We assume the x's are increasing and equally-spaced.
    :param y: The dependent variable (say of length n)
    :param x: The independent variable (must have the same length n).  Must be strictly
        increasing and equally-spaced.
    :param window_length: The order (default 5) of the Savitsky-Golay filter used.
        (Ignored if the x's are not equally-spaced.)  Must be odd and at least 3
    :param poly_order: The degree (default 2) of the filter polynomial used.  Must
        be less than the window_length
    :param deriv_order: The order of derivative to compute (default 1)
    :param axis: The axis of the array x along which the filter is to be applied. Default is -1.
    :return Derivatives.
    """
    window_length = min(window_length, len(x))

    if not (poly_order < window_length):
        raise ValueError(f"{poly_order} < {window_length} does not hold!")

    dx = torch.diff(x, dim=-1)
    if not (dx > 0).all():
        raise RuntimeError("dx is not monotonically increasing!")

    dx = dx.mean()
    derivative: torch.Tensor = batch_savgol_filter(
        y,
        polyorder=poly_order,
        window_length=window_length,
        deriv=deriv_order,
        delta=dx,
        axis=axis,
    )
    return derivative


def _within_bound(
    metric: torch.tensor,  # (B, N, T)
    min_bound: Optional[float] = None,
    max_bound: Optional[float] = None,
) -> torch.Tensor:
    """
    Determines wether values in batch-dim are within bounds.
    :param metric: metric values
    :param min_bound: minimum bound, defaults to None
    :param max_bound: maximum bound, defaults to None
    :return: array of booleans wether metric values are within bounds
    """
    min_bound = torch.tensor(min_bound if min_bound is not None else float("-inf"), dtype=metric.dtype, device=metric.device)
    max_bound = torch.tensor(max_bound if max_bound is not None else float("inf"), dtype=metric.dtype, device=metric.device)

    within = (metric > min_bound) & (metric < max_bound)
    return torch.all(within, dim=-1)


def _compute_lon_acceleration(
    states: torch.tensor,  # (B, N, T, 11)
    time_steps_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Compute longitudinal acceleration over batch-dim of simulated proposals
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :return: longitudinal acceleration within bound
    """
    B, N, T, n_states = states.shape
    lon_acceleration = _extract_ego_acceleration(
        states, acceleration_coordinate="x", window_length=T
    )
    return _within_bound(
        lon_acceleration, min_bound=min_lon_accel, max_bound=max_lon_accel
    )


def _compute_lat_acceleration(
    states: torch.tensor,   # (B, N, T, 11)
    time_steps_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Compute lateral acceleration over batch-dim of simulated proposals
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :return: lateral acceleration within bound
    """
    B, N, T, n_states = states.shape
    lat_acceleration = _extract_ego_acceleration(
        states, acceleration_coordinate="y", window_length=T
    )
    return _within_bound(
        lat_acceleration, min_bound=-max_abs_lat_accel, max_bound=max_abs_lat_accel
    )


def _compute_jerk_metric(
    states: torch.tensor,    # (B, N, T, 11)
    time_steps_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Compute absolute jerk over batch-dim of simulated proposals
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :return: absolute jerk within bound
    """
    B, N, T, n_states = states.shape
    jerk_metric = _extract_ego_jerk(
        states,
        acceleration_coordinate="magnitude",
        time_steps_s=time_steps_s,
        window_length=T,
    )
    return _within_bound(
        jerk_metric, min_bound=-max_abs_mag_jerk, max_bound=max_abs_mag_jerk
    )


def _compute_lon_jerk_metric(
    states: torch.tensor,   # (B, N, T, 11)
    time_steps_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Compute longitudinal jerk over batch-dim of simulated proposals
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :return: longitudinal jerk within bound
    """
    B, N, T, n_states = states.shape
    lon_jerk_metric = _extract_ego_jerk(
        states,
        acceleration_coordinate="x",
        time_steps_s=time_steps_s,
        window_length=T,
    )
    return _within_bound(
        lon_jerk_metric, min_bound=-max_abs_lon_jerk, max_bound=max_abs_lon_jerk
    )


def _compute_yaw_accel(
    states: torch.tensor,  # (B, N, T, 11)
    time_steps_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Compute acceleration of yaw-angle over batch-dim of simulated proposals
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :return: acceleration of yaw-angle within bound
    """
    B, N, T, n_states = states.shape
    yaw_accel_metric = _extract_ego_yaw_rate(
        states, time_steps_s, deriv_order=2, poly_order=3, window_length=T
    )
    return _within_bound(
        yaw_accel_metric, min_bound=-max_abs_yaw_accel, max_bound=max_abs_yaw_accel
    )


def _compute_yaw_rate(
    states: torch.tensor,  # (B, N, T, 11)
    time_steps_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Compute velocity of yaw-angle over batch-dim of simulated proposals
    :param states: array representation of ego state values
    :param time_steps_s: time steps [s] of time dim
    :return: velocity of yaw-angle within bound
    """
    B, N, T, n_states = states.shape
    yaw_rate_metric = _extract_ego_yaw_rate(states, time_steps_s, window_length=T)
    return _within_bound(
        yaw_rate_metric, min_bound=-max_abs_yaw_rate, max_bound=max_abs_yaw_rate
    )


def ego_is_comfortable(
    states: torch.tensor,  # (B, N, T, 11)
    time_point_s: torch.tensor  # (T)
) -> torch.Tensor:
    """
    Accumulates all within-bound comfortability metrics
    :param states: array representation of ego state values
    :param time_point_s: time steps [s] of time dim
    :return: _description_
    """
    B, N, T, n_states = states.shape
    assert T == len(time_point_s)
    assert n_states == StateIndex.size()

    device = states.device
    
    comfort_metric_functions = [
        _compute_lon_acceleration,
        _compute_lat_acceleration,
        _compute_jerk_metric,
        _compute_lon_jerk_metric,
        _compute_yaw_accel,
        _compute_yaw_rate,
    ]
    # results: torch.Tensor = np.zeros(
    #     (n_batch, len(comfort_metric_functions)), dtype=np.bool_
    # )
    results: torch.Tensor = torch.zeros(
        (B, N, len(comfort_metric_functions)), dtype=torch.bool, device=device
    )
    for idx, metric_function in enumerate(comfort_metric_functions):
        res = metric_function(states, time_point_s)
        results[:, :, idx] = res

    return results
