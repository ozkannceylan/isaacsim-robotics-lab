"""Lab 3: UR5e + Robotiq 2F-85 hybrid position-force control at 5 N.

Ports ``mujoco-robotics-lab`` Lab 3 C1/C2: approach the table, detect contact
from ``mj_contactForce`` on wrist_3_link + Robotiq bodies, then regulate
``F_desired = 5 N`` while holding or tracing in XY. Pinocchio is replaced by
MuJoCo analytical FK / Jacobian / gravity.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.analytical import AnalyticalModel  # noqa: E402
from shared.lab34_runtime import (  # noqa: E402
    live_ncon,
    make_lab34_sim,
    sim_arm_torques_to_ctrl,
    sim_mj_model_data,
    sim_runtime_metrics,
    sim_solver_mj_model,
)
from shared.robotiq import (  # noqa: E402
    DEFAULT_APPROACH_HEIGHT,
    DT,
    TABLE_SURFACE_Z,
    arm_qpos,
    arm_qvel,
    clip_torques,
    compute_above_table_config,
    ee_body_ids,
    gravity_torque,
    pad_arm_qpos,
    read_contact_force_z,
    site_jacobian_arm,
    site_pose,
    table_geom_id,
)
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import build_ur5e_robotiq_scene, robotiq_available  # noqa: E402

F_DESIRED = 5.0
FORCE_BAND_N = 1.0
CONTACT_DETECT_N = 0.5
XY_HOLD = np.array([0.40, 0.0], dtype=np.float64)
LINE_START = np.array([0.40, 0.0], dtype=np.float64)
LINE_END = np.array([0.45, 0.0], dtype=np.float64)
HYBRID_KP = 500.0
HYBRID_KD = 50.0
TRACE_KP = 2000.0
TRACE_KD = 100.0
K_FP = 5.0
K_FI = 10.0
K_DZ = 30.0
ALPHA_FILTER = 0.2
APPROACH_KP = 800.0
APPROACH_KD = 80.0
DESCENT_SPEED = 0.05
IN_BAND_GATE = 90.0
XY_GATE_MM = 5.0


@dataclass
class HybridGains:
    """Gains for hybrid position-force control. ``F_desired`` is 5 N."""

    K_p: float = HYBRID_KP
    K_d: float = HYBRID_KD
    K_fp: float = K_FP
    K_fi: float = K_FI
    F_desired: float = F_DESIRED


def generate_line_trajectory(
    xy_start: np.ndarray,
    xy_end: np.ndarray,
    duration: float,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray]:
    """Straight-line XY trajectory with a quintic time law."""
    n = int(duration / dt)
    t_arr = np.linspace(0.0, 1.0, n)
    s = 10 * t_arr**3 - 15 * t_arr**4 + 6 * t_arr**5
    ds = (30 * t_arr**2 - 60 * t_arr**3 + 30 * t_arr**4) / duration
    direction = np.asarray(xy_end, dtype=np.float64) - np.asarray(xy_start, dtype=np.float64)
    positions = xy_start[np.newaxis, :] + s[:, np.newaxis] * direction[np.newaxis, :]
    velocities = ds[:, np.newaxis] * direction[np.newaxis, :]
    return positions, velocities


def compute_hybrid_torque(
    analytical: AnalyticalModel,
    q: np.ndarray,
    qd: np.ndarray,
    xy_des: np.ndarray,
    xyd_des: np.ndarray | None,
    f_measured: float,
    force_integral: float,
    gains: HybridGains,
) -> tuple[np.ndarray, float]:
    """XY impedance + Z PI force, mapped through ``J^T``, plus gravity."""
    pos, _rot = site_pose(analytical, q)
    jac = site_jacobian_arm(analytical, q)[:3, :]
    v_cur = jac @ qd
    g = gravity_torque(analytical, q)
    pos_err_xy = np.zeros(3, dtype=np.float64)
    pos_err_xy[0] = float(xy_des[0]) - float(pos[0])
    pos_err_xy[1] = float(xy_des[1]) - float(pos[1])
    vel_des = np.zeros(3, dtype=np.float64)
    if xyd_des is not None:
        vel_des[0] = float(xyd_des[0])
        vel_des[1] = float(xyd_des[1])
    vel_err = vel_des - v_cur
    vel_err[2] = 0.0
    f_pos = gains.K_p * pos_err_xy + gains.K_d * vel_err
    force_err = gains.F_desired - float(f_measured)
    force_integral = float(force_integral) + force_err * DT
    max_integral = 20.0 / max(gains.K_fi, 1e-6)
    force_integral = float(np.clip(force_integral, -max_integral, max_integral))
    f_force = np.zeros(3, dtype=np.float64)
    f_force[2] = -(gains.K_fp * force_err + gains.K_fi * force_integral)
    f_force[2] -= K_DZ * float(v_cur[2])
    tau = jac.T @ (f_pos + f_force) + g
    return tau, force_integral


def _solver_contact_ids(sim: Any) -> tuple[list[int], int]:
    """Resolve EE bodies and the table geom on the model that owns contact ids."""
    mj_model = sim_solver_mj_model(sim)
    ee_ids = ee_body_ids(mj_model)
    table_gid = table_geom_id(mj_model)
    if int(table_gid) < 0 or int(table_gid) >= int(mj_model.ngeom):
        raise RuntimeError(
            f"table_gid {table_gid} is outside solver ngeom {int(mj_model.ngeom)}"
        )
    table_body = int(mj_model.geom_bodyid[int(table_gid)])
    if table_body < 0 or table_body >= int(mj_model.nbody):
        raise RuntimeError(
            f"table geom_bodyid {table_body} is outside solver nbody {int(mj_model.nbody)}"
        )
    return ee_ids, table_gid


def _read_force(sim: Any, ee_ids: list[int], table_gid: int) -> float:
    if live_ncon(sim) == 0:
        return 0.0
    mj_model, mj_data, contact_geoms = sim_mj_model_data(sim)
    if int(table_gid) >= int(mj_model.ngeom):
        raise RuntimeError(
            f"table_gid {table_gid} is outside contact mj_model.ngeom {int(mj_model.ngeom)}"
        )
    if contact_geoms is not None:
        ngeom = int(mj_model.ngeom)
        for g1, g2 in contact_geoms:
            if int(g1) < 0 or int(g2) < 0 or int(g1) >= ngeom or int(g2) >= ngeom:
                raise RuntimeError(
                    f"contact_geoms {(g1, g2)} mismatch solver ngeom {ngeom}"
                )
    return read_contact_force_z(mj_model, mj_data, ee_ids, table_gid, contact_geoms)


def _ee_pos(analytical: AnalyticalModel, sim: Any) -> np.ndarray:
    pos, _rot = site_pose(analytical, arm_qpos(sim.get_qpos()))
    return pos


def run_hybrid_force_sim(
    device: str = "cpu",
    xy_des: np.ndarray = XY_HOLD,
    gains: HybridGains | None = None,
    duration: float = 8.0,
    graphed: int = 0,
) -> dict[str, np.ndarray]:
    """Approach the table, then hold XY while regulating 5 N."""
    if gains is None:
        gains = HybridGains()
    if int(graphed) == 1 and device != "cuda":
        raise RuntimeError("--graphed 1 requires --device cuda")
    bundle = build_ur5e_robotiq_scene(with_table=True)
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    sim = make_lab34_sim(bundle, device)
    q_start = compute_above_table_config(analytical, xy_des)
    sim.reset(pad_arm_qpos(bundle.mj_model, q_start))
    ee_ids, table_gid = _solver_contact_ids(sim)
    n_steps = int(duration / DT)
    time_arr = np.zeros(n_steps)
    q_arr = np.zeros((n_steps, bundle.mj_model.nq))
    force_z_arr = np.zeros(n_steps)
    ee_pos_arr = np.zeros((n_steps, 3))
    phase_arr = np.zeros(n_steps, dtype=int)
    ncon_arr = np.zeros(n_steps, dtype=int)
    force_integral = 0.0
    contact_established = False
    fz_filtered = 0.0
    graph = _maybe_graph(sim, graphed)
    for i in range(n_steps):
        t = i * DT
        q = arm_qpos(sim.get_qpos())
        qd = arm_qvel(sim.get_qvel())
        fz_raw = _read_force(sim, ee_ids, table_gid)
        fz_filtered = ALPHA_FILTER * fz_raw + (1.0 - ALPHA_FILTER) * fz_filtered
        ee_pos = _ee_pos(analytical, sim)
        if not contact_established and fz_filtered > CONTACT_DETECT_N:
            contact_established = True
        if not contact_established:
            phase_arr[i] = 0
            z_target = max(DEFAULT_APPROACH_HEIGHT - DESCENT_SPEED * t, TABLE_SURFACE_Z - 0.002)
            x_target = np.array([xy_des[0], xy_des[1], z_target], dtype=np.float64)
            pos, _rot = site_pose(analytical, q)
            jac = site_jacobian_arm(analytical, q)[:3, :]
            v_cur = jac @ qd
            force = APPROACH_KP * (x_target - pos) + APPROACH_KD * (-v_cur)
            tau = jac.T @ force + gravity_torque(analytical, q)
        else:
            phase_arr[i] = 1
            tau, force_integral = compute_hybrid_torque(
                analytical, q, qd, xy_des, None, fz_filtered, force_integral, gains
            )
        time_arr[i] = t
        q_arr[i] = sim.get_qpos()
        force_z_arr[i] = fz_filtered
        ee_pos_arr[i] = ee_pos
        ncon_arr[i] = live_ncon(sim)
        _apply_step(sim, analytical, tau, graph)
    return {
        "time": time_arr,
        "q": q_arr,
        "ee_pos": ee_pos_arr,
        "force_z": force_z_arr,
        "phase": phase_arr,
        "ncon": ncon_arr,
        "sim": sim,
        "bundle": bundle,
    }


def run_line_trace(
    device: str = "cpu",
    xy_start: np.ndarray = LINE_START,
    xy_end: np.ndarray = LINE_END,
    gains: HybridGains | None = None,
    settle_time: float = 1.5,
    trace_duration: float = 6.0,
    post_time: float = 1.0,
    graphed: int = 0,
) -> dict[str, np.ndarray]:
    """Capstone: approach, settle, trace a 50 mm line at 5 N, then hold."""
    if gains is None:
        gains = HybridGains(K_p=TRACE_KP, K_d=TRACE_KD)
    if int(graphed) == 1 and device != "cuda":
        raise RuntimeError("--graphed 1 requires --device cuda")
    bundle = build_ur5e_robotiq_scene(with_table=True)
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    sim = make_lab34_sim(bundle, device)
    xy_traj, xyd_traj = generate_line_trajectory(xy_start, xy_end, trace_duration, DT)
    q_start = compute_above_table_config(analytical, xy_start)
    sim.reset(pad_arm_qpos(bundle.mj_model, q_start))
    ee_ids, table_gid = _solver_contact_ids(sim)
    n_steps = int(15.0 / DT)
    time_list: list[float] = []
    q_list: list[np.ndarray] = []
    ee_list: list[np.ndarray] = []
    force_list: list[float] = []
    phase_list: list[int] = []
    xy_des_list: list[np.ndarray] = []
    ncon_list: list[int] = []
    force_integral = 0.0
    fz_filtered = 0.0
    contact_established = False
    contact_time = None
    settle_done = False
    trace_start_time = None
    trace_done = False
    graph = _maybe_graph(sim, graphed)
    for i in range(n_steps):
        t = i * DT
        q = arm_qpos(sim.get_qpos())
        qd = arm_qvel(sim.get_qvel())
        fz_raw = _read_force(sim, ee_ids, table_gid)
        fz_filtered = ALPHA_FILTER * fz_raw + (1.0 - ALPHA_FILTER) * fz_filtered
        ee_pos = _ee_pos(analytical, sim)
        if not contact_established and fz_filtered > CONTACT_DETECT_N:
            contact_established = True
            contact_time = t
        if not contact_established:
            phase = 0
            z_target = max(DEFAULT_APPROACH_HEIGHT - DESCENT_SPEED * t, TABLE_SURFACE_Z - 0.002)
            x_target = np.array([xy_start[0], xy_start[1], z_target], dtype=np.float64)
            xy_des_cur = xy_start.copy()
            pos, _rot = site_pose(analytical, q)
            jac = site_jacobian_arm(analytical, q)[:3, :]
            v_cur = jac @ qd
            force = APPROACH_KP * (x_target - pos) + APPROACH_KD * (-v_cur)
            tau = jac.T @ force + gravity_torque(analytical, q)
        elif not settle_done:
            phase = 1
            xy_des_cur = xy_start.copy()
            tau, force_integral = compute_hybrid_torque(
                analytical, q, qd, xy_start, None, fz_filtered, force_integral, gains
            )
            if contact_time is not None and t - contact_time >= settle_time:
                settle_done = True
                trace_start_time = t
        elif not trace_done:
            phase = 2
            t_since = t - float(trace_start_time)
            traj_idx = min(int(t_since / DT), len(xy_traj) - 1)
            xy_des_cur = xy_traj[traj_idx]
            tau, force_integral = compute_hybrid_torque(
                analytical, q, qd, xy_des_cur, xyd_traj[traj_idx], fz_filtered, force_integral, gains
            )
            if t_since >= trace_duration:
                trace_done = True
        else:
            phase = 3
            xy_des_cur = xy_end.copy()
            tau, force_integral = compute_hybrid_torque(
                analytical, q, qd, xy_end, None, fz_filtered, force_integral, gains
            )
            if t - (float(trace_start_time) + trace_duration) >= post_time:
                time_list.append(t)
                q_list.append(sim.get_qpos().copy())
                ee_list.append(ee_pos)
                force_list.append(fz_filtered)
                phase_list.append(phase)
                xy_des_list.append(xy_des_cur)
                ncon_list.append(live_ncon(sim))
                break
        time_list.append(t)
        q_list.append(sim.get_qpos().copy())
        ee_list.append(ee_pos)
        force_list.append(fz_filtered)
        phase_list.append(phase)
        xy_des_list.append(np.asarray(xy_des_cur, dtype=np.float64).copy())
        ncon_list.append(live_ncon(sim))
        _apply_step(sim, analytical, tau, graph)
    return {
        "time": np.asarray(time_list, dtype=np.float64),
        "q": np.stack(q_list, axis=0),
        "ee_pos": np.stack(ee_list, axis=0),
        "force_z": np.asarray(force_list, dtype=np.float64),
        "phase": np.asarray(phase_list, dtype=int),
        "xy_des": np.stack(xy_des_list, axis=0),
        "ncon": np.asarray(ncon_list, dtype=int),
        "sim": sim,
        "bundle": bundle,
    }


def _maybe_graph(sim: Any, graphed: int) -> Any | None:
    if int(graphed) != 1:
        return None
    from labs.lab_02_ur5e_cube.run import _capture_step_graph

    return _capture_step_graph(sim)


def _apply_step(sim: Any, analytical: AnalyticalModel, tau: np.ndarray, graph: Any | None) -> None:
    del analytical
    ctrl = sim_arm_torques_to_ctrl(sim, clip_torques(tau))
    if graph is None:
        sim.step(ctrl)
        return
    from labs.lab_02_ur5e_cube.run import _launch_graphed_step

    _launch_graphed_step(sim, ctrl, graph)
    note_step = getattr(sim, "note_solver_step", None)
    if callable(note_step):
        note_step()


def _hybrid_metrics(results: dict[str, np.ndarray], xy_des: np.ndarray, gains: HybridGains) -> dict[str, Any]:
    phase = results["phase"]
    hybrid_mask = phase == 1
    if not np.any(hybrid_mask):
        return {
            "contact_established": False,
            "mean_force_n": 0.0,
            "in_band_pct": 0.0,
            "max_xy_error_mm": float("inf"),
            "passed": False,
        }
    hybrid_start = int(np.argmax(hybrid_mask))
    settle_idx = min(hybrid_start + 500, len(results["force_z"]) - 1)
    fz = results["force_z"][settle_idx:]
    xy_err = np.sqrt(
        (results["ee_pos"][settle_idx:, 0] - xy_des[0]) ** 2 + (results["ee_pos"][settle_idx:, 1] - xy_des[1]) ** 2
    ) * 1000.0
    mean_force = float(np.mean(fz))
    in_band = float(np.mean(np.abs(fz - gains.F_desired) < FORCE_BAND_N) * 100.0)
    max_xy = float(np.max(xy_err))
    return {
        "contact_established": True,
        "mean_force_n": mean_force,
        "in_band_pct": in_band,
        "max_xy_error_mm": max_xy,
        "passed": bool(abs(mean_force - gains.F_desired) < FORCE_BAND_N and in_band > IN_BAND_GATE and max_xy < XY_GATE_MM),
    }


def _trace_metrics(results: dict[str, np.ndarray], gains: HybridGains) -> dict[str, Any]:
    trace_mask = results["phase"] == 2
    if not np.any(trace_mask):
        return {
            "trace_reached": False,
            "mean_force_n": 0.0,
            "in_band_pct": 0.0,
            "max_xy_error_mm": float("inf"),
            "passed": False,
        }
    fz = results["force_z"][trace_mask]
    xy_err = np.linalg.norm(results["ee_pos"][trace_mask, :2] - results["xy_des"][trace_mask], axis=1) * 1000.0
    in_band = float(np.mean(np.abs(fz - gains.F_desired) < FORCE_BAND_N) * 100.0)
    max_xy = float(np.max(xy_err))
    return {
        "trace_reached": True,
        "mean_force_n": float(np.mean(fz)),
        "in_band_pct": in_band,
        "max_xy_error_mm": max_xy,
        "passed": bool(in_band > IN_BAND_GATE and max_xy < XY_GATE_MM),
    }


def run_lab3(
    device: str = "cpu",
    mode: str = "line",
    graphed: int = 0,
    record: Path | None = None,
    out_json: Path | None = None,
    render_mp4: Path | None = None,
    num_envs: int = 1,
) -> dict[str, object]:
    """Run Lab 3 hold or line-trace and return gate metrics."""
    if not robotiq_available():
        raise FileNotFoundError("Menagerie UR5e/Robotiq is missing; run tools/setup_menagerie.py")
    if int(num_envs) != 1:
        raise ValueError("Lab 3 force control is N=1; contact wrenches are read per world")
    if device == "cuda":
        require_cuda()
    wall_t0 = time.perf_counter()
    if mode == "hold":
        gains = HybridGains()
        results = run_hybrid_force_sim(device=device, gains=gains, graphed=graphed)
        metrics = _hybrid_metrics(results, XY_HOLD, gains)
        xy_des = XY_HOLD
    elif mode == "line":
        gains = HybridGains(K_p=TRACE_KP, K_d=TRACE_KD)
        results = run_line_trace(device=device, gains=gains, graphed=graphed)
        metrics = _trace_metrics(results, gains)
        xy_des = LINE_END
    else:
        raise ValueError("mode must be 'hold' or 'line'")
    wall_s = time.perf_counter() - wall_t0
    sim = results["sim"]
    backend = sim.metrics()
    ncon_max = int(np.max(results["ncon"])) if len(results["ncon"]) else 0
    payload: dict[str, object] = {
        "lab": "lab_03_ur5e_force",
        "mode": mode,
        "device_requested": device,
        "device_name": backend.get("device_name", backend.get("backend_env", device)),
        "solver_mode": backend["solver_mode"],
        "overflow_count": int(backend["overflow_count"]),
        "ncon": ncon_max,
        "ncon_final": int(results["ncon"][-1]) if len(results["ncon"]) else 0,
        "num_envs": 1,
        "graphed": int(graphed),
        "f_desired_n": F_DESIRED,
        "force_band_n": FORCE_BAND_N,
        "xy_des": np.asarray(xy_des, dtype=np.float64).tolist(),
        "visual_classes": list(results["bundle"].visual_classes),
        "collider_classes": list(results["bundle"].collider_classes),
        **metrics,
        **sim_runtime_metrics(sim, len(results["ncon"]), wall_s, ncon_max),
        "passed": bool(metrics["passed"] and int(backend["overflow_count"]) == 0),
    }
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            record,
            qpos=results["q"],
            ee=results["ee_pos"],
            force_z=results["force_z"],
            phase=results["phase"],
            dt=np.array([DT]),
            table_pos=np.array([0.45, 0.0, 0.30]),
            table_size=np.array([0.30, 0.40, 0.015]),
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
            "Lab 3 gate failed: "
            f"mode={mode}, mean_force={payload.get('mean_force_n')}, "
            f"in_band={payload.get('in_band_pct')}, max_xy={payload.get('max_xy_error_mm')}"
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for Lab 3 force control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--mode", default="line", choices=("line", "hold"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--graphed", type=int, default=0, choices=(0, 1))
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--render-mp4", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    payload = run_lab3(
        device=args.device,
        mode=args.mode,
        graphed=args.graphed,
        record=args.record,
        out_json=args.out_json,
        render_mp4=args.render_mp4,
        num_envs=args.num_envs,
    )
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
