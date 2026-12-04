"""Validate generated motion in native BWM coordinates, before scene export."""

import numpy as np


def validate_generated_motion(trajectories, validity, keep_mask, limits, dt=0.5):
    """Return the first rejection reason, or None for a passing candidate.

    Inputs have shape (agents, time, 8), (agents, time), and (agents, time, 8).
    Check transitions touching generated states, including both fixed boundaries.
    Fully replayed tracks and wholly historical transitions are not screened.
    """
    trajectories = np.asarray(trajectories)
    validity = np.asarray(validity)
    generated = ~np.asarray(keep_mask, dtype=bool).all(axis=-1)
    for agent in np.flatnonzero(generated.any(axis=-1)):
        states = trajectories[agent]
        if not np.isfinite(validity[agent]).all() or not (validity[agent] > 0.5).all():
            return f"agent {agent}: controlled trajectory has missing frames"
        if not np.isfinite(states).all():
            return f"agent {agent}: non-finite trajectory state"
        if (states[:, 6:8] <= 0).any():
            return f"agent {agent}: non-positive vehicle dimensions"

        changed = generated[agent]
        edges = changed[:-1] | changed[1:]
        edge_velocity = np.diff(states[:, :2], axis=0) / dt
        endpoint_speed = np.linalg.norm(states[:, 4:6], axis=-1)
        edge_speed = np.linalg.norm(edge_velocity, axis=-1)
        touched = changed.copy()
        touched[:-1] |= edges
        touched[1:] |= edges
        peak_speed = max(endpoint_speed[touched].max(), edge_speed[edges].max())
        if peak_speed > limits["max_speed_mps"]:
            return f"agent {agent}: speed {peak_speed:.3f} m/s exceeds limit"

        # A position jump must not be hidden by a plausible stored velocity.
        mean_velocity = (states[:-1, 4:6] + states[1:, 4:6]) / 2
        residual = np.linalg.norm(edge_velocity - mean_velocity, axis=-1)
        if residual[edges].max() > limits["max_velocity_error_mps"]:
            index = int(np.flatnonzero(edges & (residual > limits["max_velocity_error_mps"]))[0])
            return f"agent {agent}: velocity mismatch at frames {index}->{index + 1} ({residual[index]:.3f} m/s)"

        position_accel = np.linalg.norm(np.diff(edge_velocity, axis=0) / dt, axis=-1)
        accel_windows = edges[:-1] | edges[1:]
        velocity_accel = np.linalg.norm(np.diff(states[:, 4:6], axis=0) / dt, axis=-1)
        peak_accel = velocity_accel[edges].max()
        if accel_windows.any():
            peak_accel = max(peak_accel, position_accel[accel_windows].max())
        if peak_accel > limits["max_acceleration_mps2"]:
            return f"agent {agent}: acceleration {peak_accel:.3f} m/s^2 exceeds limit"
    return None
