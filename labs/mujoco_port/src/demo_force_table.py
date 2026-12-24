"""Lab 3 port: hybrid XY line trace with 5 N vertical force regulation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from capture import maybe_create_recorder
from kinematics import (
    Q_HOME,
    fk_tool0,
    gravity_torque,
    home_rotation,
    jacobian_tool0,
    solve_ik,
)
from kinematics import _rotation_error
from runtime import MODELS_DIR, make_backend, resolve_backend, resolve_device, write_metrics

TABLE_SURFACE_Z = 0.17
CONTACT_Z = 0.18  # tool_site height when the 10 mm probe contacts the table
XY_START = np.array([0.40, -0.12], dtype=np.float64)
XY_END = np.array([0.40, 0.12], dtype=np.float64)
F_DESIRED = 5.0
KP_XY = 1800.0
KD_XY = 110.0
KP_Z = 900.0
KD_Z = 80.0
KP_ROT = 50.0
KD_ROT = 5.0
KP_F = 0.25
KI_F = 1.5
# 0.24 m in 5 s peaks near 0.09 m/s and the sliding contact drops out.
# 20 s keeps the raw 5 N band without changing the line endpoints.
TRACE_DURATION_S = 20.0
SETTLE_S = 0.6
JOINT_DAMPING = np.array([3.0, 3.0, 2.5, 0.6, 0.6, 0.4], dtype=np.float64)


def _clip_tau(tau: np.ndarray) -> np.ndarray:
    """Clip torques to the MJCF motor limits."""
    return np.clip(tau, -180.0, 180.0)


def cartesian_wrench_torque(
    q: np.ndarray,
    qd: np.ndarray,
    force_xyz: np.ndarray,
    rot_des: np.ndarray,
) -> np.ndarray:
    """Map a 6D Cartesian wrench to joint torques with gravity and damping."""
    jac = np.asarray(jacobian_tool0(q), dtype=np.float64)
    _pos, rot_cur = fk_tool0(q)
    omega = jac[3:, :] @ np.asarray(qd, dtype=np.float64)
    moment = KP_ROT * _rotation_error(rot_des, rot_cur) - KD_ROT * omega
    wrench = np.concatenate([np.asarray(force_xyz, dtype=np.float64), moment])
    tau = jac.T @ wrench + gravity_torque(q) - JOINT_DAMPING * np.asarray(qd, dtype=np.float64)
    return _clip_tau(tau)


def run_force_table(
    backend: str = "auto",
    device: str = "auto",
    num_envs: int = 1,
    steps: int = 26000,
    record_dir: Path | None = None,
    width: int = 960,
    height: int = 540,
    fps: int = 30,
    metrics_out: Path | None = None,
    overwrite: bool = False,
    trace_duration_s: float = TRACE_DURATION_S,
) -> dict:
    """Approach the table, regulate 5 N, and sweep a straight XY line."""
    if trace_duration_s <= 0.0:
        raise ValueError(f"trace_duration_s must be positive, got {trace_duration_s}")
    resolved_backend = resolve_backend(backend)
    resolved_device = resolve_device(device)
    sim = make_backend(
        MODELS_DIR / "scene_table.xml",
        backend=backend,
        device=device,
        num_envs=num_envs,
        add_ground=True,
    )
    rot_des = home_rotation()
    q_above, ok, err = solve_ik(
        np.array([XY_START[0], XY_START[1], CONTACT_Z + 0.06]),
        q_init=Q_HOME,
        rot_des=rot_des,
        max_iter=120,
    )
    if not ok:
        raise RuntimeError(f"IK failed above table, err={err:.4f}")
    q_batch = np.repeat(q_above.reshape(1, 6), num_envs, axis=0)
    sim.reset(q_batch)

    recorder = maybe_create_recorder(
        record_dir,
        width=width,
        height=height,
        fps=fps,
        title="UR5e force table",
        backend=sim.name,
        device=resolved_device,
        num_envs=num_envs,
        overwrite=overwrite,
    )
    record_every = max(int(round(1.0 / (fps * sim.dt))), 1)

    force_i = np.zeros(num_envs, dtype=np.float64)
    fz_filt = np.zeros(num_envs, dtype=np.float64)
    contact = np.zeros(num_envs, dtype=bool)
    phase = np.zeros((steps, num_envs), dtype=np.int32)
    fz_hist = []
    fz_raw_hist = []
    xy_err_hist = []
    t0 = time.perf_counter()

    approach_z = CONTACT_Z + 0.06
    settle_start = np.full(num_envs, np.nan, dtype=np.float64)
    trace_start = np.full(num_envs, np.nan, dtype=np.float64)

    for step in range(steps):
        t = step * sim.dt
        q = sim.get_q()
        qd = sim.get_qd()
        ee = sim.get_ee_pos()
        reading = sim.read_force()
        if not reading.ok:
            raise RuntimeError(f"Force read failed: source={reading.source}")
        fz_raw = np.asarray(reading.force_n, dtype=np.float64).reshape(num_envs)
        fz_filt = 0.25 * fz_raw + 0.75 * fz_filt
        contact |= fz_raw > 0.4

        tau = np.zeros((num_envs, 6), dtype=np.float64)
        xy_des = np.repeat(XY_START.reshape(1, 2), num_envs, axis=0)
        for env_i in range(num_envs):
            jac = np.asarray(jacobian_tool0(q[env_i]), dtype=np.float64)
            vel = jac[:3, :] @ qd[env_i]
            if not contact[env_i]:
                phase[step, env_i] = 0
                z_des = max(approach_z - 0.035 * t, CONTACT_Z - 0.004)
                force = np.array(
                    [
                        KP_XY * (XY_START[0] - ee[env_i, 0]) - KD_XY * vel[0],
                        KP_XY * (XY_START[1] - ee[env_i, 1]) - KD_XY * vel[1],
                        KP_Z * (z_des - ee[env_i, 2]) - KD_Z * vel[2],
                    ]
                )
            else:
                if not np.isfinite(settle_start[env_i]):
                    settle_start[env_i] = t
                y_dot = 0.0
                if t - settle_start[env_i] < SETTLE_S:
                    phase[step, env_i] = 1
                    y_des = float(XY_START[1])
                else:
                    if not np.isfinite(trace_start[env_i]):
                        trace_start[env_i] = t
                    u = float(np.clip((t - trace_start[env_i]) / trace_duration_s, 0.0, 1.0))
                    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
                    ds = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / trace_duration_s
                    y_des = float((1.0 - s) * XY_START[1] + s * XY_END[1])
                    y_dot = float(ds * (XY_END[1] - XY_START[1]))
                    phase[step, env_i] = 2 if u < 1.0 else 3
                xy_des[env_i, 1] = y_des
                # Regulate on the raw contact force so a filtered lag cannot hide dropouts.
                err_f = F_DESIRED - float(fz_raw[env_i])
                force_i[env_i] = float(np.clip(force_i[env_i] + err_f * sim.dt, -1.2, 1.2))
                f_cmd = F_DESIRED + KP_F * err_f + KI_F * force_i[env_i]
                f_cmd = float(np.clip(f_cmd, 4.2, 6.2))
                force = np.array(
                    [
                        KP_XY * (XY_START[0] - ee[env_i, 0]) - KD_XY * vel[0],
                        KP_XY * (y_des - ee[env_i, 1]) + 50.0 * y_dot - KD_XY * vel[1],
                        -f_cmd - 90.0 * vel[2],
                    ]
                )
            tau[env_i] = cartesian_wrench_torque(q[env_i], qd[env_i], force, rot_des)

        sim.step(tau)
        ee_after = sim.get_ee_pos()
        fz_hist.append(fz_filt.copy())
        fz_raw_hist.append(fz_raw.copy())
        xy_err_hist.append(np.linalg.norm(ee_after[:, :2] - xy_des, axis=1))

        if recorder is not None and step % record_every == 0:
            handles = sim.newton_handles()
            if handles is not None:
                model, _solver, state = handles
                recorder.capture(
                    model,
                    state,
                    sim_time=t,
                    metric_label="Fz",
                    metric_value=f"{float(fz_filt[0]):.2f}N",
                    target_point=np.array([xy_des[0, 0], xy_des[0, 1], CONTACT_Z]),
                    force_arrow=(
                        ee_after[0],
                        ee_after[0] + np.array([0.0, 0.0, -0.02 * float(fz_filt[0])]),
                    ),
                )

    elapsed = time.perf_counter() - t0
    if recorder is not None:
        recorder.close()

    fz_arr = np.asarray(fz_hist, dtype=np.float64)
    fz_raw_arr = np.asarray(fz_raw_hist, dtype=np.float64)
    xy_arr = np.asarray(xy_err_hist, dtype=np.float64)
    in_band_env = []
    mean_env = []
    mean_filt_env = []
    xy_env = []
    for env_i in range(num_envs):
        trace_mask = phase[:, env_i] == 2
        if not np.any(trace_mask):
            raise RuntimeError(f"Force trace phase never started for env {env_i}")
        fz_trace = fz_raw_arr[trace_mask, env_i]
        in_band_env.append(float(np.mean(np.abs(fz_trace - F_DESIRED) <= 1.0) * 100.0))
        mean_env.append(float(np.mean(fz_trace)))
        mean_filt_env.append(float(np.mean(fz_arr[trace_mask, env_i])))
        xy_env.append(float(np.max(xy_arr[trace_mask, env_i]) * 1000.0))
    in_band = float(min(in_band_env))
    metrics = {
        "backend": sim.name,
        "device": resolved_device,
        "num_envs": int(num_envs),
        "steps": int(steps),
        "dt": float(sim.dt),
        "in_band_pct": in_band,
        "mean_fz": float(np.mean(mean_env)),
        "mean_fz_filtered": float(np.mean(mean_filt_env)),
        "max_xy_error_mm": float(max(xy_env)),
        "elapsed_s": elapsed,
        "contact_established": bool(np.all(contact)),
        "force_source": sim.read_force().source,
        "sensor_count": int(getattr(sim, "sensor_count", getattr(getattr(sim, "model", None), "nsensor", 0))),
        "trace_duration_s": float(trace_duration_s),
    }
    write_metrics(metrics, metrics_out)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the force-table demo."""
    parser = argparse.ArgumentParser(description="UR5e table force line trace")
    parser.add_argument("--backend", default="auto", choices=("auto", "newton", "mujoco"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=26000)
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true", help="Skip ViewerGL capture.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing frame PNGs.")
    parser.add_argument(
        "--trace-duration-s",
        type=float,
        default=TRACE_DURATION_S,
        help="Y-sweep duration in seconds. Default 20 keeps the raw 5 N gate.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    record_dir = None if args.no_render else args.record_dir
    return run_force_table(
        backend=args.backend,
        device=args.device,
        num_envs=args.num_envs,
        steps=args.steps,
        record_dir=record_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        metrics_out=args.metrics_out,
        overwrite=args.overwrite,
        trace_duration_s=args.trace_duration_s,
    )


if __name__ == "__main__":
    main()
