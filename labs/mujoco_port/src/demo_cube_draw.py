"""Lab 2 port: batched UR5e 3D cube drawing with DLS IK and PD+gravity control."""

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
from kinematics import Q_HOME, gravity_torque, home_rotation, pd_gravity_torque, solve_ik
from runtime import MODELS_DIR, make_backend, resolve_backend, resolve_device

CUBE_CENTER = np.array([0.45, 0.0, 0.45], dtype=np.float64)
CUBE_SIDE = 0.18
KP = np.array([1600.0, 1600.0, 1400.0, 400.0, 400.0, 280.0], dtype=np.float64)
KD = np.array([70.0, 70.0, 60.0, 16.0, 16.0, 12.0], dtype=np.float64)


def cube_vertices(center: np.ndarray = CUBE_CENTER, side: float = CUBE_SIDE) -> np.ndarray:
    """Return the 8 cube vertices, shape ``(8, 3)``."""
    half = 0.5 * float(side)
    offsets = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=np.float64,
    )
    return offsets + np.asarray(center, dtype=np.float64).reshape(1, 3)


def cube_draw_path() -> list[int]:
    """Vertex visitation order that draws all 12 edges without lifting."""
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (0, 4),
        (4, 5),
        (5, 1),
        (5, 6),
        (6, 2),
        (6, 7),
        (7, 3),
        (7, 4),
    ]
    path = [edges[0][0]]
    for _a, b in edges:
        path.append(b)
    return path


def interpolate_cube_targets(num_steps: int, phase: float = 0.0) -> np.ndarray:
    """Sample Cartesian targets along the cube edges.

    Args:
        num_steps: Number of samples.
        phase: Fractional cycle offset in ``[0, 1)`` for multi-env staggering.

    Returns:
        Target positions ``(num_steps, 3)``.
    """
    verts = cube_vertices()
    path = cube_draw_path()
    n_edges = len(path) - 1
    targets = np.zeros((num_steps, 3), dtype=np.float64)
    for i in range(num_steps):
        u = (i / max(num_steps - 1, 1) + phase) % 1.0
        if phase == 0.0 and i == num_steps - 1:
            u = 1.0
        edge_f = u * n_edges
        edge_i = min(int(edge_f), n_edges - 1)
        local = min(edge_f - edge_i, 1.0)
        # Cosine ease along each edge.
        s = 0.5 - 0.5 * np.cos(np.pi * local)
        a = verts[path[edge_i]]
        b = verts[path[edge_i + 1]]
        targets[i] = (1.0 - s) * a + s * b
    return targets


def run_cube_draw(
    backend: str = "auto",
    device: str = "auto",
    num_envs: int = 1,
    steps: int = 1500,
    record_dir: Path | None = None,
    width: int = 960,
    height: int = 540,
    fps: int = 30,
    metrics_out: Path | None = None,
) -> dict:
    """Run the cube-drawing demo and return tracking metrics."""
    resolved_backend = resolve_backend(backend)
    resolved_device = resolve_device(device)
    sim = make_backend(
        MODELS_DIR / "ur5e.xml",
        backend=resolved_backend,
        device=resolved_device,
        num_envs=num_envs,
        add_ground=True,
    )
    rot_des = home_rotation()
    phases = np.linspace(0.0, 1.0, num_envs, endpoint=False)
    target_traj = [interpolate_cube_targets(steps, phase=float(p)) for p in phases]

    q_traj = []
    for env_i in range(num_envs):
        q_sol, ok, err = solve_ik(
            target_traj[env_i][0], q_init=Q_HOME, rot_des=rot_des, max_iter=120
        )
        if not ok:
            raise RuntimeError(f"IK failed for env {env_i} start pose, err={err:.4f} m")
        qs = [q_sol.copy()]
        q_prev = q_sol.copy()
        for step in range(1, steps):
            q_prev, ok, err = solve_ik(
                target_traj[env_i][step],
                q_init=q_prev,
                rot_des=rot_des,
                max_iter=30,
                tol=5e-4,
            )
            if not ok:
                raise RuntimeError(
                    f"IK failed for env {env_i} step {step}, err={err:.4f} m"
                )
            qs.append(q_prev.copy())
        q_traj.append(np.stack(qs, axis=0))
    q_cmd = np.stack([traj[0] for traj in q_traj], axis=0)
    sim.reset(q_cmd)
    for _ in range(150):
        q = sim.get_q()
        qd = sim.get_qd()
        sim.step(pd_gravity_torque(q, qd, q_cmd, KP, KD))

    recorder = maybe_create_recorder(
        record_dir,
        width=width,
        height=height,
        fps=fps,
        title="UR5e cube draw",
        backend=resolved_backend,
        device=resolved_device,
        num_envs=num_envs,
    )
    record_every = max(int(round(1.0 / (fps * sim.dt))), 1)
    trails: list[list[np.ndarray]] = [[] for _ in range(num_envs)]

    errors = []
    peak_torque = 0.0
    t0 = time.perf_counter()
    for step in range(steps):
        q = sim.get_q()
        qd = sim.get_qd()
        q_des = np.stack([q_traj[env_i][step] for env_i in range(num_envs)], axis=0)
        nxt = min(step + 1, steps - 1)
        q_nxt = np.stack([q_traj[env_i][nxt] for env_i in range(num_envs)], axis=0)
        qd_des = (q_nxt - q_des) / sim.dt
        tau = KP * (q_des - q) + KD * (qd_des - qd) + gravity_torque(q)
        tau = np.clip(tau, -180.0, 180.0)
        peak_torque = max(peak_torque, float(np.max(np.abs(tau))))
        sim.step(tau)
        ee = sim.get_ee_pos()
        desired = np.stack([target_traj[env_i][step] for env_i in range(num_envs)], axis=0)
        err = np.linalg.norm(ee - desired, axis=1)
        errors.append(err)
        if recorder is not None and step % record_every == 0:
            handles = sim.newton_handles()
            if handles is not None:
                model, _solver, state = handles
                trails[0].append(ee[0].copy())
                recorder.capture(
                    model,
                    state,
                    sim_time=step * sim.dt,
                    metric_label="RMSE_mm",
                    metric_value=f"{float(np.sqrt(np.mean(np.square(errors)))) * 1000:.2f}",
                    trail=trails[0],
                    cube_center=CUBE_CENTER,
                    cube_side=CUBE_SIDE,
                    target_point=desired[0],
                )
    elapsed = time.perf_counter() - t0
    if recorder is not None:
        recorder.close()

    err_arr = np.asarray(errors, dtype=np.float64)
    rmse_mm = float(np.sqrt(np.mean(np.square(err_arr))) * 1000.0)
    max_mm = float(np.max(err_arr) * 1000.0)
    metrics = {
        "backend": resolved_backend,
        "device": resolved_device,
        "num_envs": int(num_envs),
        "steps": int(steps),
        "rmse_mm": rmse_mm,
        "max_error_mm": max_mm,
        "peak_torque_nm": peak_torque,
        "elapsed_s": elapsed,
        "steps_per_sec": float(steps * num_envs / max(elapsed, 1e-9)),
        "cube_center": CUBE_CENTER.tolist(),
        "cube_side_m": CUBE_SIDE,
    }
    if metrics_out is not None:
        Path(metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the cube-drawing demo."""
    parser = argparse.ArgumentParser(description="Batched UR5e 3D cube drawing")
    parser.add_argument("--backend", default="auto", choices=("auto", "newton", "mujoco"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true", help="Skip ViewerGL capture.")
    return parser


def main(argv: list[str] | None = None) -> dict:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    record_dir = None if args.no_render else args.record_dir
    return run_cube_draw(
        backend=args.backend,
        device=args.device,
        num_envs=args.num_envs,
        steps=args.steps,
        record_dir=record_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        metrics_out=args.metrics_out,
    )


if __name__ == "__main__":
    main()
