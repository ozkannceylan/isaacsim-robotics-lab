"""Lab 6: dual UR5e coordinated approach and cooperative box carry.

Ports ``mujoco-robotics-lab`` Lab 6 M0-M5 at ``bccdbd14``. The source scene has
no Robotiq grippers; this port keeps that weld-based carry and attaches two
Menagerie UR5e models with prefixes ``left_`` and ``right_``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.analytical import AnalyticalModel  # noqa: E402
from shared.dual_arm import (  # noqa: E402
    LEFT_JOINT_SLICE,
    M1_ERR_GATE,
    M1_KD,
    M1_KP,
    M1_TARGETS,
    M1_VEL_GATE,
    M2_FK_CONFIGS,
    M2_FK_GATE_MM,
    M2_IK_GATE_MM,
    M3_ARRIVAL_GATE_MS,
    M3_EE_GATE_MM,
    M3_KD,
    M3_KP,
    M3_ZDOT_GATE,
    M4_KD,
    M4_KP,
    Q_HOME_LEFT,
    Q_HOME_RIGHT,
    RIGHT_JOINT_SLICE,
    BimanualStateMachine,
    DualArmJointPD,
    DualArmModel,
    DualArmRuntime,
    compute_ee_targets_from_box,
    find_collision_free_ik,
    lab6_home_qpos,
    pad_dual_qpos,
)
from shared.lab34_runtime import make_lab34_sim, sim_runtime_metrics  # noqa: E402
from shared.robotiq import DT  # noqa: E402
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import LAB6_BOX_INIT_POS, build_lab6_dual_scene, menagerie_available  # noqa: E402


def _bundle_and_models():
    bundle = build_lab6_dual_scene()
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    dual = DualArmModel(analytical)
    return bundle, analytical, dual


def run_m0(bundle) -> dict[str, object]:
    """Validate joint counts, actuator counts, and downward EE sites at home."""
    model = bundle.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = lab6_home_qpos(bundle)
    mujoco.mj_forward(model, data)
    n_hinge = sum(1 for i in range(model.njnt) if int(model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_HINGE))
    dots = {}
    for name in ("left_ee_site", "right_ee_site"):
        site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))
        z_axis = data.site_xmat[site_id].reshape(3, 3)[:, 2]
        dots[name] = float(np.dot(z_axis, np.array([0.0, 0.0, -1.0])))
    passed = n_hinge == 12 and int(model.nu) == 12 and all(value > 0.9 for value in dots.values())
    return {
        "n_hinge": int(n_hinge),
        "nu": int(model.nu),
        "nq": int(model.nq),
        "ee_down_dot": dots,
        "passed": bool(passed),
    }


def run_m1(device: str, graphed: int, record: bool) -> dict[str, object]:
    """Independent joint PD through the three source targets."""
    bundle, analytical, _dual = _bundle_and_models()
    sim = make_lab34_sim(bundle, device)
    runtime = DualArmRuntime(sim, analytical, bundle, graphed=graphed, record=record)
    controller = DualArmJointPD(analytical, kp=M1_KP, kd=M1_KD)
    sim.reset(lab6_home_qpos(bundle))
    for _ in range(int(1.0 / DT)):
        runtime.step_pd(controller, Q_HOME_LEFT, Q_HOME_RIGHT)
    results = []
    max_err = 0.0
    max_vel = 0.0
    sat_events = 0
    for label, q_left, q_right in M1_TARGETS:
        for _ in range(int(3.0 / DT)):
            runtime.step_pd(controller, q_left, q_right)
            if controller.saturated:
                sat_events += 1
        errors_left = []
        errors_right = []
        vels_left = []
        vels_right = []
        measure_start = int(1.5 / DT)
        for step in range(int(2.0 / DT)):
            runtime.step_pd(controller, q_left, q_right)
            if controller.saturated:
                sat_events += 1
            if step >= measure_start:
                qpos = sim.get_qpos()
                qvel = sim.get_qvel()
                errors_left.append(np.abs(q_left - qpos[LEFT_JOINT_SLICE]))
                errors_right.append(np.abs(q_right - qpos[RIGHT_JOINT_SLICE]))
                vels_left.append(np.abs(qvel[LEFT_JOINT_SLICE]))
                vels_right.append(np.abs(qvel[RIGHT_JOINT_SLICE]))
        err_l = float(np.max(errors_left))
        err_r = float(np.max(errors_right))
        vel_l = float(np.max(vels_left))
        vel_r = float(np.max(vels_right))
        max_err = max(max_err, err_l, err_r)
        max_vel = max(max_vel, vel_l, vel_r)
        results.append(
            {
                "label": label,
                "max_err_left": err_l,
                "max_err_right": err_r,
                "max_vel_left": vel_l,
                "max_vel_right": vel_r,
            }
        )
    return {
        "targets": results,
        "max_err_rad": max_err,
        "max_vel_rad_s": max_vel,
        "saturation_events": sat_events,
        "ncon_max": int(runtime.ncon_max),
        "duration_s": float(runtime.t),
        "sim": sim,
        "runtime": runtime,
        "passed": bool(max_err < M1_ERR_GATE and max_vel < M1_VEL_GATE),
    }


def run_m2(bundle, dual: DualArmModel) -> dict[str, object]:
    """FK cross-check against MuJoCo sites and IK round-trip."""
    model = bundle.mj_model
    data = mujoco.MjData(model)
    max_fk = 0.0
    for _label, q_left, q_right in M2_FK_CONFIGS:
        data.qpos[:] = pad_dual_qpos(model, q_left, q_right)
        mujoco.mj_forward(model, data)
        for arm, q_arm in (("left", q_left), ("right", q_right)):
            site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_ee_site"))
            pos, _rot = dual.fk(arm, q_left, q_right)
            max_fk = max(max_fk, float(np.linalg.norm(pos - data.site_xpos[site_id])))
    rng = np.random.default_rng(42)
    for _ in range(15):
        q_left = rng.uniform(-2.0, 2.0, size=6)
        q_right = rng.uniform(-2.0, 2.0, size=6)
        data.qpos[:] = pad_dual_qpos(model, q_left, q_right)
        mujoco.mj_forward(model, data)
        for arm in ("left", "right"):
            site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_ee_site"))
            pos, _rot = dual.fk(arm, q_left, q_right)
            max_fk = max(max_fk, float(np.linalg.norm(pos - data.site_xpos[site_id])))
    max_ik = 0.0
    ik_ok = True
    for arm, seed in (("left", 42), ("right", 99)):
        q_home = Q_HOME_LEFT if arm == "left" else Q_HOME_RIGHT
        other = Q_HOME_RIGHT if arm == "left" else Q_HOME_LEFT
        rng_arm = np.random.default_rng(seed)
        for _ in range(10):
            q = q_home + rng_arm.uniform(-0.8, 0.8, size=6)
            q_left = q if arm == "left" else other
            q_right = other if arm == "left" else q
            target_pos, target_rot = dual.fk(arm, q_left, q_right)
            q_sol, converged, _info = dual.ik(arm, target_pos, target_rot, q_other=other)
            if not converged:
                ik_ok = False
            q_left_sol = q_sol if arm == "left" else other
            q_right_sol = other if arm == "left" else q_sol
            achieved, _rot = dual.fk(arm, q_left_sol, q_right_sol)
            max_ik = max(max_ik, float(np.linalg.norm(achieved - target_pos)))
    return {
        "max_fk_error_mm": max_fk * 1000.0,
        "max_ik_roundtrip_mm": max_ik * 1000.0,
        "ik_converged": bool(ik_ok),
        "passed": bool(max_fk * 1000.0 < M2_FK_GATE_MM and ik_ok and max_ik * 1000.0 < M2_IK_GATE_MM),
    }


def run_m3(device: str, graphed: int, record: bool) -> dict[str, object]:
    """Coordinated approach to the 5 cm grasp standoff."""
    bundle, analytical, dual = _bundle_and_models()
    sim = make_lab34_sim(bundle, device)
    runtime = DualArmRuntime(sim, analytical, bundle, graphed=graphed, record=record)
    controller = DualArmJointPD(analytical, kp=M3_KP, kd=M3_KD)
    sim.reset(lab6_home_qpos(bundle))
    box_pos = LAB6_BOX_INIT_POS.copy()
    box_rot = np.eye(3)
    left_app, left_app_rot, right_app, right_app_rot = compute_ee_targets_from_box(box_pos, box_rot, 0.10)
    q_left_app, ok_la = find_collision_free_ik(
        dual, "left", left_app, left_app_rot, Q_HOME_LEFT, bundle.mj_model, Q_HOME_RIGHT, seed=12345
    )
    q_right_app, ok_ra = find_collision_free_ik(
        dual, "right", right_app, right_app_rot, Q_HOME_RIGHT, bundle.mj_model, Q_HOME_LEFT, seed=12345
    )
    if not ok_la or not ok_ra or q_left_app is None or q_right_app is None:
        raise RuntimeError(f"M3 approach IK failed: left={ok_la}, right={ok_ra}")
    left_grasp, left_grasp_rot, right_grasp, right_grasp_rot = compute_ee_targets_from_box(box_pos, box_rot, 0.05)
    q_left_grasp, ok_lg = find_collision_free_ik(
        dual, "left", left_grasp, left_grasp_rot, Q_HOME_LEFT, bundle.mj_model, q_right_app, q_init=q_left_app, seed=12345
    )
    q_right_grasp, ok_rg = find_collision_free_ik(
        dual, "right", right_grasp, right_grasp_rot, Q_HOME_RIGHT, bundle.mj_model, q_left_app, q_init=q_right_app, seed=12345
    )
    if not ok_lg or not ok_rg or q_left_grasp is None or q_right_grasp is None:
        raise RuntimeError(f"M3 grasp IK failed: left={ok_lg}, right={ok_rg}")
    for _ in range(int(1.0 / DT)):
        runtime.step_pd(controller, Q_HOME_LEFT, Q_HOME_RIGHT)

    def _settle(q_left: np.ndarray, q_right: np.ndarray) -> tuple[float | None, float | None]:
        left_count = 0
        right_count = 0
        left_time = None
        right_time = None
        for step in range(int(8.0 / DT)):
            runtime.step_pd(controller, q_left, q_right)
            qpos = sim.get_qpos()
            err_l = float(np.max(np.abs(q_left - qpos[LEFT_JOINT_SLICE])))
            err_r = float(np.max(np.abs(q_right - qpos[RIGHT_JOINT_SLICE])))
            left_count = left_count + 1 if err_l < 0.005 else 0
            right_count = right_count + 1 if err_r < 0.005 else 0
            t_now = (step + 1) * DT
            if left_time is None and left_count >= int(0.5 / DT):
                left_time = t_now - 0.5
            if right_time is None and right_count >= int(0.5 / DT):
                right_time = t_now - 0.5
            if left_time is not None and right_time is not None:
                for _ in range(int(0.5 / DT)):
                    runtime.step_pd(controller, q_left, q_right)
                break
        return left_time, right_time

    p1_left, p1_right = _settle(q_left_app, q_right_app)
    p2_left, p2_right = _settle(q_left_grasp, q_right_grasp)
    qpos = sim.get_qpos()
    left_pos, left_rot = dual.fk("left", qpos[LEFT_JOINT_SLICE], qpos[RIGHT_JOINT_SLICE])
    right_pos, right_rot = dual.fk("right", qpos[LEFT_JOINT_SLICE], qpos[RIGHT_JOINT_SLICE])
    err_left = float(np.linalg.norm(left_pos - left_grasp) * 1000.0)
    err_right = float(np.linalg.norm(right_pos - right_grasp) * 1000.0)
    dir_left = box_pos - left_pos
    dir_left = dir_left / max(float(np.linalg.norm(dir_left)), 1.0e-12)
    dir_right = box_pos - right_pos
    dir_right = dir_right / max(float(np.linalg.norm(dir_right)), 1.0e-12)
    dot_left = float(np.dot(left_rot[:, 2], dir_left))
    dot_right = float(np.dot(right_rot[:, 2], dir_right))
    p1_diff = None if p1_left is None or p1_right is None else abs(p1_left - p1_right) * 1000.0
    p2_diff = None if p2_left is None or p2_right is None else abs(p2_left - p2_right) * 1000.0
    passed = bool(
        err_left < M3_EE_GATE_MM
        and err_right < M3_EE_GATE_MM
        and p1_diff is not None
        and p2_diff is not None
        and p1_diff < M3_ARRIVAL_GATE_MS
        and p2_diff < M3_ARRIVAL_GATE_MS
        and dot_left > M3_ZDOT_GATE
        and dot_right > M3_ZDOT_GATE
    )
    return {
        "ee_err_left_mm": err_left,
        "ee_err_right_mm": err_right,
        "arrival_diff_p1_ms": p1_diff,
        "arrival_diff_p2_ms": p2_diff,
        "zdot_left": dot_left,
        "zdot_right": dot_right,
        "ncon_max": int(runtime.ncon_max),
        "duration_s": float(runtime.t),
        "sim": sim,
        "runtime": runtime,
        "passed": passed,
    }


def run_m4(device: str, graphed: int, record: bool) -> dict[str, object]:
    """Cooperative weld carry, lift, +Y transport, and place."""
    bundle, analytical, dual = _bundle_and_models()
    sim = make_lab34_sim(bundle, device)
    runtime = DualArmRuntime(sim, analytical, bundle, graphed=graphed, record=record)
    controller = DualArmJointPD(analytical, kp=M4_KP, kd=M4_KD)
    machine = BimanualStateMachine(runtime, dual, controller)
    result = machine.run()
    result["sim"] = sim
    result["runtime"] = runtime
    return result


def run_lab6(
    device: str = "cpu",
    stage: str = "all",
    graphed: int = 0,
    record: Path | None = None,
    out_json: Path | None = None,
    render_mp4: Path | None = None,
) -> dict[str, object]:
    """Run one Lab 6 stage or the full M0-M5 sequence.

    ``m5`` reuses the M4 cooperative-carry pipeline. The source capstone is the
    same lift, ``+Y`` carry, and place sequence, so ``--stage all`` reports the
    same carry metrics for both stages.
    """
    if not menagerie_available():
        raise FileNotFoundError("Menagerie UR5e is missing; run tools/setup_menagerie.py")
    if device == "cuda":
        require_cuda()
    if int(graphed) == 1 and device != "cuda":
        raise RuntimeError("--graphed 1 requires --device cuda")
    stages = ("m0", "m1", "m2", "m3", "m4", "m5") if stage == "all" else (stage,)
    if any(item not in {"m0", "m1", "m2", "m3", "m4", "m5"} for item in stages):
        raise ValueError("stage must be m0|m1|m2|m3|m4|m5|all")
    bundle, _analytical, dual = _bundle_and_models()
    wall_t0 = time.perf_counter()
    stage_payloads: dict[str, object] = {}
    sim = None
    runtime = None
    ncon_max = 0
    n_steps = 0
    record_q: list[np.ndarray] = []
    record_box: list[np.ndarray] = []
    for item in stages:
        if item == "m0":
            stage_payloads["m0"] = run_m0(bundle)
        elif item == "m1":
            result = run_m1(device, graphed, record is not None)
            sim = result.pop("sim")
            runtime = result.pop("runtime")
            stage_payloads["m1"] = result
        elif item == "m2":
            stage_payloads["m2"] = run_m2(bundle, dual)
        elif item == "m3":
            result = run_m3(device, graphed, record is not None)
            sim = result.pop("sim")
            runtime = result.pop("runtime")
            stage_payloads["m3"] = result
        elif item in {"m4", "m5"}:
            # M5 is the source capstone of the same cooperative carry as M4.
            # Both stages intentionally execute run_m4 and report those metrics.
            result = run_m4(device, graphed, record is not None)
            sim = result.pop("sim")
            runtime = result.pop("runtime")
            stage_payloads[item] = result
        current = stage_payloads[item]
        if isinstance(current, dict):
            ncon_max = max(ncon_max, int(current.get("ncon_max", 0)))
            n_steps += int(round(float(current.get("duration_s", 0.0)) / DT))
        if runtime is not None and record is not None:
            record_q.extend(runtime.log_q)
            record_box.extend(runtime.log_box)
    n_steps = max(n_steps, 1)
    wall_s = time.perf_counter() - wall_t0
    passed = all(bool(stage_payloads[item]["passed"]) for item in stages if item in stage_payloads)
    backend = sim.metrics() if sim is not None else {"solver_mode": "mujoco_cpu", "overflow_count": 0, "device_name": device}
    payload: dict[str, object] = {
        "lab": "lab_06_dual_arm",
        "stage": stage,
        "device_requested": device,
        "device_name": backend.get("device_name", backend.get("backend_env", device)),
        "solver_mode": backend["solver_mode"],
        "overflow_count": int(backend["overflow_count"]),
        "graphed": int(graphed),
        "stages": stage_payloads,
        "n_steps": int(n_steps),
        **sim_runtime_metrics(sim if sim is not None else type("S", (), {"get_data_into_calls": 0})(), n_steps, wall_s, ncon_max),
        "passed": bool(passed and int(backend["overflow_count"]) == 0),
    }
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        q_arr = np.stack(record_q, axis=0) if record_q else lab6_home_qpos(bundle).reshape(1, -1)
        box_arr = np.stack(record_box, axis=0) if record_box else LAB6_BOX_INIT_POS.reshape(1, 3)
        np.savez(record, qpos=q_arr, box=box_arr, dt=np.array([DT]))
        payload["record"] = str(record)
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        serializable = json.loads(json.dumps(payload, default=_json_default))
        out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        payload = serializable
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
        raise RuntimeError(f"Lab 6 gate failed for stage={stage}: {payload['stages']}")
    return payload


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for Lab 6 dual-arm stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--stage", default="all", choices=("m0", "m1", "m2", "m3", "m4", "m5", "all"))
    parser.add_argument("--graphed", type=int, default=0, choices=(0, 1))
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--render-mp4", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    payload = run_lab6(
        device=args.device,
        stage=args.stage,
        graphed=args.graphed,
        record=args.record,
        out_json=args.out_json,
        render_mp4=args.render_mp4,
    )
    print(json.dumps(payload, indent=2, default=_json_default))
    return payload


if __name__ == "__main__":
    main()
