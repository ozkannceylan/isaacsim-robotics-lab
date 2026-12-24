"""Quintic, cubic, min-jerk trajectories and a SciPy time-scaling smoother."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def _as_vec(value: np.ndarray | float) -> np.ndarray:
    """Return ``value`` as a float64 vector."""
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _clip_time(time_s: float | np.ndarray, duration: float) -> np.ndarray:
    """Clip sample times into ``[0, duration]``."""
    if duration <= 0.0:
        raise ValueError("duration must be positive")
    return np.clip(np.asarray(time_s, dtype=np.float64), 0.0, float(duration))


def cubic_profile(
    q0: np.ndarray | float,
    qf: np.ndarray | float,
    duration: float,
    time_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic rest-to-rest profile with zero endpoint velocity.

    Args:
        q0: Start position, scalar or ``(D,)``.
        qf: End position, same shape as ``q0``.
        duration: Segment duration in seconds.
        time_s: Sample time or array of times.

    Returns:
        Position, velocity, and acceleration at ``time_s``.
    """
    start = _as_vec(q0)
    delta = _as_vec(qf) - start
    t = _clip_time(time_s, duration)
    t2 = t * t
    t3 = t2 * t
    inv_t2 = 1.0 / (duration * duration)
    inv_t3 = inv_t2 / duration
    pos = start + (3.0 * inv_t2 * t2 - 2.0 * inv_t3 * t3)[..., None] * delta
    vel = (6.0 * inv_t2 * t - 6.0 * inv_t3 * t2)[..., None] * delta
    acc = (6.0 * inv_t2 - 12.0 * inv_t3 * t)[..., None] * delta
    return _squeeze_profile(pos, vel, acc, start.size == 1 and np.isscalar(q0), np.isscalar(time_s) or np.asarray(time_s).ndim == 0)


def quintic_profile(
    q0: np.ndarray | float,
    qf: np.ndarray | float,
    duration: float,
    time_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quintic rest-to-rest profile with zero endpoint velocity and acceleration."""
    start = _as_vec(q0)
    delta = _as_vec(qf) - start
    t = _clip_time(time_s, duration)
    s = t / duration
    s2 = s * s
    s3 = s2 * s
    s4 = s3 * s
    s5 = s4 * s
    blend = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
    dblend = (30.0 * s2 - 60.0 * s3 + 30.0 * s4) / duration
    ddblend = (60.0 * s - 180.0 * s2 + 120.0 * s3) / (duration * duration)
    pos = start + blend[..., None] * delta
    vel = dblend[..., None] * delta
    acc = ddblend[..., None] * delta
    return _squeeze_profile(pos, vel, acc, start.size == 1 and np.isscalar(q0), np.isscalar(time_s) or np.asarray(time_s).ndim == 0)


def min_jerk_profile(
    q0: np.ndarray | float,
    qf: np.ndarray | float,
    duration: float,
    time_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum-jerk rest-to-rest profile.

    The unique 5th-order polynomial that zeros endpoint velocity and
    acceleration is the same blend used by ``quintic_profile``.
    """
    return quintic_profile(q0, qf, duration, time_s)


def sample_times(duration: float, dt: float) -> np.ndarray:
    """Return inclusive sample times from 0 to ``duration`` at step ``dt``."""
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    n = int(round(float(duration) / float(dt)))
    return np.linspace(0.0, float(duration), n + 1, dtype=np.float64)


def multi_segment_quintic(
    waypoints: np.ndarray,
    durations: np.ndarray | list[float],
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chain quintic segments through ``waypoints``.

    Args:
        waypoints: Array ``(N, D)``.
        durations: Segment durations, length ``N-1``.
        dt: Sample period.

    Returns:
        Times ``(T,)``, positions, velocities, accelerations ``(T, D)``.
    """
    points = np.asarray(waypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError("waypoints must have shape (N, D) with N >= 2")
    segs = np.asarray(durations, dtype=np.float64).reshape(-1)
    if segs.size != points.shape[0] - 1:
        raise ValueError("durations length must be len(waypoints) - 1")
    times: list[np.ndarray] = []
    pos: list[np.ndarray] = []
    vel: list[np.ndarray] = []
    acc: list[np.ndarray] = []
    t_offset = 0.0
    for i, duration in enumerate(segs):
        rel = sample_times(float(duration), dt)
        if i > 0:
            rel = rel[1:]
        p, v, a = quintic_profile(points[i], points[i + 1], float(duration), rel)
        times.append(rel + t_offset)
        pos.append(np.atleast_2d(p) if np.asarray(p).ndim == 1 else np.asarray(p))
        vel.append(np.atleast_2d(v) if np.asarray(v).ndim == 1 else np.asarray(v))
        acc.append(np.atleast_2d(a) if np.asarray(a).ndim == 1 else np.asarray(a))
        t_offset += float(duration)
    return (
        np.concatenate(times, axis=0),
        np.concatenate(pos, axis=0),
        np.concatenate(vel, axis=0),
        np.concatenate(acc, axis=0),
    )


def smooth_time_scale(
    times: np.ndarray,
    values: np.ndarray,
    duration: float,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample a path with a clamped cubic spline and a quintic time law.

    The geometric samples stay on the original path. Time is warped with a
    rest-to-rest quintic so the replay starts and stops at zero speed.
    """
    t_in = np.asarray(times, dtype=np.float64).reshape(-1)
    y_in = np.asarray(values, dtype=np.float64)
    if y_in.ndim == 1:
        y_in = y_in.reshape(-1, 1)
    if t_in.size < 2 or y_in.shape[0] != t_in.size:
        raise ValueError("times and values must share a length of at least 2")
    spline = CubicSpline(t_in, y_in, axis=0, bc_type="clamped")
    s_t = sample_times(duration, duration / max(int(n_samples) - 1, 1))
    s, sd, _sdd = quintic_profile(0.0, 1.0, duration, s_t)
    path_t = t_in[0] + s * (t_in[-1] - t_in[0])
    pos = spline(path_t)
    dpath_ds = spline(path_t, 1)
    # Chain rule: dy/dt = dy/d(path_t) * d(path_t)/ds * ds/dt
    scale = (t_in[-1] - t_in[0])
    vel = dpath_ds * (scale * sd)[:, None]
    acc = np.gradient(vel, s_t, axis=0)
    return s_t, pos, vel, acc


def _squeeze_profile(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    scalar_value: bool,
    scalar_time: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop the vector axis for scalar inputs and the time axis for a scalar t."""
    if scalar_time and pos.ndim == 2 and pos.shape[0] == 1:
        pos, vel, acc = pos[0], vel[0], acc[0]
    if scalar_value and scalar_time:
        return np.asarray(pos).reshape(()), np.asarray(vel).reshape(()), np.asarray(acc).reshape(())
    if scalar_value:
        return np.asarray(pos).reshape(-1), np.asarray(vel).reshape(-1), np.asarray(acc).reshape(-1)
    return pos, vel, acc
