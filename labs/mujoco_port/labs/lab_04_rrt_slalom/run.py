"""Lab 4: RRT* slalom through four staggered tabletop boxes.

Ports ``mujoco-robotics-lab`` Lab 4 capstone: collision-free IK on 9 Cartesian
waypoints at z=0.56 m, per-segment RRT*, shortcutting, quintic timing, and
PD + gravity execution. Collision truth is the executed MuJoCo geometry.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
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
    obstacle_contacts,
    sim_arm_torques_to_ctrl,
    sim_runtime_metrics,
)
from shared.planning import (  # noqa: E402
    IK_ERROR_TOL,
    JOINT_LOWER,
    JOINT_UPPER,
    MIN_CLEARANCE_M,
    PLANNER_GOAL_BIAS,
    PLANNER_GOAL_TOLERANCE,
    PLANNER_MAX_ITER,
    PLANNER_REWIRE_RADIUS,
    PLANNER_SAMPLING_MARGIN,
    PLANNER_SEED_BANK,
    PLANNER_STEP_SIZE,
    SHORTCUT_ITER,
    SLALOM_LABELS,
    SLALOM_WAYPOINTS,
    ClearanceAwareChecker,
    CollisionChecker,
    RRTStarPlanner,
    build_ik_seed_bank,
    densify_path,
    parameterize_topp_ra,
    scaled_limits,
    shortcut_path,
)
from shared.robotiq import (  # noqa: E402
    DT,
    NUM_ARM_JOINTS,
    arm_qpos,
    arm_qvel,
    clip_torques,
    gravity_torque,
    pad_arm_qpos,
    site_pose,
    solve_ik_xy,
)
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import build_ur5e_robotiq_scene, robotiq_available  # noqa: E402

KP = 400.0
KD = 40.0
HOLD_S = 0.5
RMS_GATE_RAD = 0.05
FINAL_GATE_RAD = 0.10
GOAL_TOL_M = 0.02


def solve_waypoints(cc: CollisionChecker, analytical: AnalyticalModel) -> tuple[list[np.ndarray], np.ndarray]:
    """Solve collision-free IK configs for each slalom waypoint."""
    seeds = build_ik_seed_bank()
    configs: list[np.ndarray] = []
    clearances: list[float] = []
    for idx, target in enumerate(SLALOM_WAYPOINTS):
        best: tuple[float, float, np.ndarray] | None = None
        candidates = list(seeds)
        if configs:
            prev = configs[-1]
            candidates = [prev, prev + np.array([0.5, 0, 0, 0, 0, 0]), prev - np.array([0.5, 0, 0, 0, 0, 0])] + candidates
        for seed in candidates:
            q = solve_ik_xy(analytical, target[:2], float(target[2]), seed, max_iter=160)
            ee, _rot = site_pose(analytical, q)
            if float(np.linalg.norm(ee - target)) > IK_ERROR_TOL:
                continue
            if not cc.is_collision_free(q):
                continue
            clr = float(cc.compute_min_obstacle_distance(q))
            if clr < MIN_CLEARANCE_M:
                continue
            cont = float(np.linalg.norm(q - configs[-1])) if configs else 0.0
            score = (clr, -cont)
            if best is None or score > (best[0], best[1]):
                best = (clr, -cont, q.copy())
        if best is None:
            raise RuntimeError(f"IK failed for waypoint {idx} ({SLALOM_LABELS[idx]}): {target}")
        configs.append(best[2])
        clearances.append(best[0])
    return configs, np.asarray(clearances, dtype=np.float64)


def plan_segments(
    checker: ClearanceAwareChecker,
    configs: list[np.ndarray],
) -> tuple[list[np.ndarray], float, int]:
    """Plan each slalom segment with RRT* and concatenate the shortcut paths."""
    full_path: list[np.ndarray] = []
    total_time = 0.0
    total_nodes = 0
    for i in range(len(configs) - 1):
        q_s, q_g = configs[i], configs[i + 1]
        lower = np.maximum(np.minimum(q_s, q_g) - PLANNER_SAMPLING_MARGIN, JOINT_LOWER)
        upper = np.minimum(np.maximum(q_s, q_g) + PLANNER_SAMPLING_MARGIN, JOINT_UPPER)
        raw = None
        planner = None
        t0 = time.perf_counter()
        for seed in PLANNER_SEED_BANK:
            planner = RRTStarPlanner(
                checker,
                joint_limits_lower=lower,
                joint_limits_upper=upper,
                step_size=PLANNER_STEP_SIZE,
                goal_bias=PLANNER_GOAL_BIAS,
                rewire_radius=PLANNER_REWIRE_RADIUS,
                goal_tolerance=PLANNER_GOAL_TOLERANCE,
            )
            raw = planner.plan(q_s, q_g, max_iter=PLANNER_MAX_ITER, rrt_star=True, seed=seed)
            if raw is not None:
                break
        dt = time.perf_counter() - t0
        total_time += dt
        if raw is None or planner is None:
            raise RuntimeError(f"RRT* failed on segment {i + 1}")
        short = shortcut_path(raw, checker, max_iter=SHORTCUT_ITER, seed=84 + i)
        total_nodes += len(planner.tree)
        if i == 0:
            full_path.extend(short)
        else:
            full_path.extend(short[1:])
    return full_path, total_time, total_nodes


def execute_trajectory(
    sim: Any,
    analytical: AnalyticalModel,
    times: np.ndarray,
    q_traj: np.ndarray,
    qd_traj: np.ndarray,
    graphed: int = 0,
) -> dict[str, np.ndarray]:
    """Track the timed joint path with PD + gravity through Menagerie servos."""
    sim.reset(pad_arm_qpos(analytical.model, q_traj[0]), pad_arm_qpos_vel(analytical.model, qd_traj[0]))
    traj_duration = float(times[-1])
    n_steps = int((traj_duration + HOLD_S) / DT) + 1
    log_time = np.zeros(n_steps)
    log_q = np.zeros((n_steps, analytical.model.nq))
    log_qd = np.zeros((n_steps, NUM_ARM_JOINTS))
    log_ee = np.zeros((n_steps, 3))
    log_ncon = np.zeros(n_steps, dtype=int)
    graph = None
    if int(graphed) == 1:
        from labs.lab_02_ur5e_cube.run import _capture_step_graph

        graph = _capture_step_graph(sim)
    max_obstacle_hits = 0
    hit_samples: list[tuple[str, str, float]] = []
    for step in range(n_steps):
        t = step * DT
        if t <= traj_duration:
            q_d = np.array([np.interp(t, times, q_traj[:, j]) for j in range(NUM_ARM_JOINTS)])
            qd_d = np.array([np.interp(t, times, qd_traj[:, j]) for j in range(NUM_ARM_JOINTS)])
        else:
            q_d = q_traj[-1]
            qd_d = np.zeros(NUM_ARM_JOINTS)
        q = arm_qpos(sim.get_qpos())
        qd = arm_qvel(sim.get_qvel())
        tau = clip_torques(KP * (q_d - q) + KD * (qd_d - qd) + gravity_torque(analytical, q))
        log_time[step] = t
        log_q[step] = sim.get_qpos()
        log_qd[step] = q_d
        ee, _rot = site_pose(analytical, q)
        log_ee[step] = ee
        ncon = live_ncon(sim)
        log_ncon[step] = ncon
        if ncon > 0:
            hits = obstacle_contacts(sim, obstacle_tokens=("box_",))
            if hits:
                max_obstacle_hits = max(max_obstacle_hits, len(hits))
                if not hit_samples:
                    hit_samples = hits[:8]
        ctrl = sim_arm_torques_to_ctrl(sim, tau)
        if graph is None:
            sim.step(ctrl)
        else:
            from labs.lab_02_ur5e_cube.run import _launch_graphed_step

            _launch_graphed_step(sim, ctrl, graph)
            note_step = getattr(sim, "note_solver_step", None)
            if callable(note_step):
                note_step()
    return {
        "time": log_time,
        "q_actual": log_q,
        "q_desired": log_qd,
        "ee_pos": log_ee,
        "ncon": log_ncon,
        "max_obstacle_hits": np.array([max_obstacle_hits]),
        "hit_samples": hit_samples,
    }


def pad_arm_qpos_vel(mj_model: Any, qd_arm: np.ndarray) -> np.ndarray:
    """Pad 6 arm velocities into a full ``qvel``."""
    qvel = np.zeros(int(mj_model.nv), dtype=np.float64)
    qvel[:NUM_ARM_JOINTS] = np.asarray(qd_arm, dtype=np.float64).reshape(NUM_ARM_JOINTS)
    return qvel


def path_smoothness(q_path: np.ndarray) -> float:
    """Mean consecutive joint-space step length after shortcutting."""
    if len(q_path) < 2:
        return 0.0
    diffs = np.linalg.norm(np.diff(q_path, axis=0), axis=1)
    return float(np.mean(diffs))


def run_lab4(
    device: str = "cpu",
    graphed: int = 0,
    record: Path | None = None,
    out_json: Path | None = None,
    render_mp4: Path | None = None,
    num_envs: int = 1,
) -> dict[str, object]:
    """Plan and execute the 4-box slalom, then apply collision and tracking gates."""
    if not robotiq_available():
        raise FileNotFoundError("Menagerie UR5e/Robotiq is missing; run tools/setup_menagerie.py")
    if int(num_envs) != 1:
        raise ValueError("Lab 4 slalom execution is N=1")
    if device == "cuda":
        require_cuda()
    if int(graphed) == 1 and device != "cuda":
        raise RuntimeError("--graphed 1 requires --device cuda")
    bundle = build_ur5e_robotiq_scene(with_obstacles=True)
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    cc = CollisionChecker(bundle)
    cc_clr = ClearanceAwareChecker(cc)
    configs, wp_clearances = solve_waypoints(cc, analytical)
    full_path, planning_time, tree_nodes = plan_segments(cc_clr, configs)
    dense = densify_path(full_path, max_step=0.02)
    vel_lim, acc_lim = scaled_limits()
    times, q_traj, qd_traj, _qdd = parameterize_topp_ra(dense, vel_lim, acc_lim, dt=DT)
    sim = make_lab34_sim(bundle, device)
    wall_t0 = time.perf_counter()
    result = execute_trajectory(sim, analytical, times, q_traj, qd_traj, graphed=graphed)
    wall_s = time.perf_counter() - wall_t0
    q_actual_arm = result["q_actual"][:, :NUM_ARM_JOINTS]
    rms = float(np.sqrt(np.mean((q_actual_arm - result["q_desired"]) ** 2)))
    final_err = float(np.linalg.norm(q_actual_arm[-1] - configs[-1]))
    n_samples = min(360, len(result["time"]))
    sample_idx = np.linspace(0, len(result["time"]) - 1, n_samples, dtype=int)
    clr_profile = np.array([cc.compute_min_obstacle_distance(q_actual_arm[i]) for i in sample_idx])
    min_clr = float(np.min(clr_profile))
    goal_ee, _rot = site_pose(analytical, q_actual_arm[-1])
    goal_err_m = float(np.linalg.norm(goal_ee - SLALOM_WAYPOINTS[-1]))
    ncon_max = int(np.max(result["ncon"])) if len(result["ncon"]) else 0
    obstacle_hit_count = int(result["max_obstacle_hits"][0])
    backend = sim.metrics()
    payload: dict[str, object] = {
        "lab": "lab_04_rrt_slalom",
        "device_requested": device,
        "device_name": backend.get("device_name", backend.get("backend_env", device)),
        "solver_mode": backend["solver_mode"],
        "overflow_count": int(backend["overflow_count"]),
        "num_envs": 1,
        "graphed": int(graphed),
        "n_waypoints": len(SLALOM_WAYPOINTS),
        "path_waypoints": len(full_path),
        "tree_nodes": int(tree_nodes),
        "planning_time_s": float(planning_time),
        "duration_s": float(times[-1]),
        "rms_rad": rms,
        "final_err_rad": final_err,
        "min_clearance_m": min_clr,
        "waypoint_clearance_m": wp_clearances.tolist(),
        "goal_err_m": goal_err_m,
        "ncon_max": ncon_max,
        **sim_runtime_metrics(sim, len(result["ncon"]), wall_s, ncon_max),
        "obstacle_contact_count": obstacle_hit_count,
        "path_smoothness_rad": path_smoothness(np.stack(full_path, axis=0)),
        "visual_classes": list(bundle.visual_classes),
        "collider_classes": list(bundle.collider_classes),
        "gate_rms_rad": RMS_GATE_RAD,
        "gate_final_rad": FINAL_GATE_RAD,
        "gate_clearance_m": MIN_CLEARANCE_M,
        "passed": bool(
            rms < RMS_GATE_RAD
            and final_err < FINAL_GATE_RAD
            and min_clr >= MIN_CLEARANCE_M
            and goal_err_m < GOAL_TOL_M
            and obstacle_hit_count == 0
            and int(backend["overflow_count"]) == 0
        ),
    }
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        path_xyz = np.stack([site_pose(analytical, q)[0] for q in full_path], axis=0)
        np.savez(
            record,
            qpos=result["q_actual"],
            ee=result["ee_pos"],
            path_xyz=path_xyz,
            waypoints=np.stack(SLALOM_WAYPOINTS, axis=0),
            dt=np.array([DT]),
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
            "Lab 4 gate failed: "
            f"rms={rms:.4f} rad, final={final_err:.4f} rad, clearance={min_clr:.4f} m, "
            f"goal={goal_err_m:.4f} m, obstacle_contacts={obstacle_hit_count}, ncon_max={ncon_max}"
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the Lab 4 slalom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--graphed", type=int, default=0, choices=(0, 1))
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--render-mp4", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    payload = run_lab4(
        device=args.device,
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
