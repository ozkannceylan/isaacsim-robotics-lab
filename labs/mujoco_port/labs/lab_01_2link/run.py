"""Lab 1: 10 cm square draw with computed-torque control."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.analytical import AnalyticalModel  # noqa: E402
from shared.runtime import CpuMuJoCoSim, NewtonSim, require_cuda  # noqa: E402
from shared.scenes import build_two_link_scene  # noqa: E402
from shared.trajectory import quintic_profile, sample_times  # noqa: E402

SQUARE_CENTER = np.array([0.30, 0.30], dtype=np.float64)
SQUARE_SIDE = 0.10
SEGMENT_DURATION = 2.0
LINK1 = 0.30
LINK2 = 0.315
KP = np.array([400.0, 400.0], dtype=np.float64)
KD = np.array([40.0, 40.0], dtype=np.float64)
TORQUE_LIMIT = 5.0
RMS_GATE_M = 1.0e-4


def square_corners() -> np.ndarray:
    """Return the four square corners, shape ``(4, 2)``."""
    half = 0.5 * SQUARE_SIDE
    cx, cy = SQUARE_CENTER
    return np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float64,
    )


def analytic_ik(xy: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """Solve planar 2-link IK and keep the branch closest to ``prev``."""
    x, y = float(xy[0]), float(xy[1])
    r2 = x * x + y * y
    c2 = (r2 - LINK1 * LINK1 - LINK2 * LINK2) / (2.0 * LINK1 * LINK2)
    c2 = float(np.clip(c2, -1.0, 1.0))
    s2_abs = math.sqrt(max(0.0, 1.0 - c2 * c2))
    candidates = []
    for s2 in (s2_abs, -s2_abs):
        q2 = math.atan2(s2, c2)
        q1 = math.atan2(y, x) - math.atan2(LINK2 * s2, LINK1 + LINK2 * c2)
        candidates.append(np.array([q1, q2], dtype=np.float64))
    if prev is None:
        return min(candidates, key=lambda q: q[1])
    return min(candidates, key=lambda q: float(np.linalg.norm(q - prev)))


def build_square_trajectory(dt: float) -> dict[str, np.ndarray]:
    """Build a quintic Cartesian square and the matching joint references."""
    corners = square_corners()
    times: list[float] = []
    xy: list[np.ndarray] = []
    xd: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    qd_list: list[np.ndarray] = []
    prev_q: np.ndarray | None = None
    t_offset = 0.0
    local = sample_times(SEGMENT_DURATION, dt)
    for seg in range(4):
        p0 = corners[seg]
        p1 = corners[(seg + 1) % 4]
        samples = local if seg == 0 else local[1:]
        for t_local in samples:
            x, vx, _ = quintic_profile(p0[0], p1[0], SEGMENT_DURATION, float(t_local))
            y, vy, _ = quintic_profile(p0[1], p1[1], SEGMENT_DURATION, float(t_local))
            target = np.array([float(x), float(y)], dtype=np.float64)
            q = analytic_ik(target, prev_q)
            prev_q = q
            times.append(t_offset + float(t_local))
            xy.append(target)
            xd.append(np.array([float(vx), float(vy)], dtype=np.float64))
            q_list.append(q)
        t_offset += SEGMENT_DURATION
    q_arr = np.stack(q_list, axis=0)
    xy_arr = np.stack(xy, axis=0)
    xd_arr = np.stack(xd, axis=0)
    qd_arr = np.zeros_like(q_arr)
    bundle = build_two_link_scene(torque_mode=True)
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    for i, q in enumerate(q_arr):
        qpos = bundle.mj_model.qpos0.copy()
        qpos[:2] = q
        jac = analytical.site_jacobian(qpos, "end_effector")[:2, :2]
        try:
            qd_arr[i] = np.linalg.solve(jac, xd_arr[i])
        except np.linalg.LinAlgError:
            qd_arr[i] = 0.0
    qdd_arr = np.gradient(qd_arr, dt, axis=0)
    return {
        "t": np.asarray(times, dtype=np.float64),
        "xy": xy_arr,
        "xd": xd_arr,
        "q": q_arr,
        "qd": qd_arr,
        "qdd": qdd_arr,
    }


def _make_sim(device: str):
    """Create a CPU MuJoCo or Newton sim. CUDA never falls back."""
    bundle = build_two_link_scene(torque_mode=True)
    requested = device.lower()
    if requested == "cuda":
        require_cuda()
        sim = NewtonSim(bundle, device="cuda")
    elif requested == "cpu":
        sim = CpuMuJoCoSim(bundle)
        sim.model.geom_contype[:] = 0
        sim.model.geom_conaffinity[:] = 0
    else:
        raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")
    return bundle, sim


def _ee_xy(analytical: AnalyticalModel, qpos: np.ndarray) -> np.ndarray:
    """Return the end-effector XY position from analytical FK."""
    pos, _rot = analytical.fk_site(qpos, "end_effector")
    return pos[:2].copy()


def run_lab1(
    device: str = "cpu",
    record: Path | None = None,
    out_json: Path | None = None,
    render_mp4: Path | None = None,
) -> dict[str, object]:
    """Track the 10 cm square and return metrics."""
    bundle, sim = _make_sim(device)
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    traj = build_square_trajectory(sim.dt)
    qpos = bundle.mj_model.qpos0.copy()
    qpos[:2] = traj["q"][0]
    sim.reset(qpos)
    errors: list[float] = []
    peak_torque = 0.0
    q_log = []
    ee_log = []
    damping = np.asarray(bundle.mj_model.dof_damping[:2], dtype=np.float64)
    for i in range(traj["q"].shape[0]):
        q_full = sim.get_qpos()
        v_full = sim.get_qvel()
        q = q_full[:2]
        v = v_full[:2]
        mass = analytical.mass_matrix(q_full)[:2, :2]
        bias = analytical.bias_forces(q_full, v_full)[:2]
        err = traj["q"][i] - q
        errd = traj["qd"][i] - v
        u = traj["qdd"][i] + KP * err + KD * errd
        tau = mass @ u + bias + damping * v
        tau = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        peak_torque = max(peak_torque, float(np.max(np.abs(tau))))
        ee = _ee_xy(analytical, q_full)
        errors.append(float(np.linalg.norm(ee - traj["xy"][i])))
        sim.step(tau)
        q_log.append(sim.get_qpos().copy())
        ee_log.append(ee)
    err_arr = np.asarray(errors, dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.square(err_arr))))
    metrics = sim.metrics()
    payload = {
        "lab": "lab_01_2link",
        "device_requested": device,
        "device_name": metrics.get("backend_env", device),
        "solver_mode": metrics["solver_mode"],
        "overflow_count": int(metrics["overflow_count"]),
        "rms_m": rms,
        "rms_mm": rms * 1000.0,
        "max_error_mm": float(np.max(err_arr) * 1000.0),
        "peak_torque_nm": peak_torque,
        "square_side_m": SQUARE_SIDE,
        "square_center": SQUARE_CENTER.tolist(),
        "steps": int(err_arr.size),
        "njmax": int(bundle.njmax),
        "nconmax": int(bundle.nconmax),
        "gate_rms_mm": 0.1,
        "passed": bool(rms < RMS_GATE_M and int(metrics["overflow_count"]) == 0),
    }
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            record,
            qpos=np.stack(q_log, axis=0),
            ee=np.stack(ee_log, axis=0),
            target=traj["xy"],
            corners=square_corners(),
            dt=np.array([sim.dt]),
        )
        payload["record"] = str(record)
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if render_mp4 is not None:
        if record is None:
            raise ValueError("--render-mp4 requires --record so playback is a separate process")
        script = Path(__file__).resolve().parent / "render_mp4.py"
        subprocess.run(
            [sys.executable, str(script), "--record", str(record), "--out", str(render_mp4)],
            check=True,
        )
        payload["render_mp4"] = str(render_mp4)
    if not payload["passed"]:
        raise RuntimeError(
            f"Lab 1 gate failed: rms={payload['rms_mm']:.4f} mm, overflow={payload['overflow_count']}"
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the Lab 1 square draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--render-mp4", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    payload = run_lab1(args.device, args.record, args.out_json, args.render_mp4)
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
