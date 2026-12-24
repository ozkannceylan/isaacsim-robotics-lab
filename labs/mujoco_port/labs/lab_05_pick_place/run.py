"""Lab 5: UR5e + Robotiq 2F-85 pick-and-place of a 40 mm cube.

Ports ``mujoco-robotics-lab`` Lab 5 at ``bccdbd14``. The custom parallel-jaw
gripper is replaced by Menagerie Robotiq 2F-85. Scene geometry, grasp heights,
state-machine phases, gains, and the 30 mm place gate stay the same.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.analytical import AnalyticalModel  # noqa: E402
from shared.grasp import (  # noqa: E402
    PLACE_TOL_MM,
    GraspCollisionChecker,
    GraspRuntime,
    GraspStateMachine,
    compute_grasp_configs,
)
from shared.lab34_runtime import make_lab34_sim, sim_runtime_metrics  # noqa: E402
from shared.robotiq import DT  # noqa: E402
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import LAB5_BOX_A_POS, LAB5_BOX_B_POS, build_lab5_grasp_scene, robotiq_available  # noqa: E402

LIFT_CLEARANCE_M = 0.08


def run_lab5(
    device: str = "cpu",
    mode: str = "cycle",
    graphed: int = 0,
    record: Path | None = None,
    out_json: Path | None = None,
    render_mp4: Path | None = None,
) -> dict[str, object]:
    """Run Lab 5 grasp-lift or the full pick-and-place cycle."""
    if not robotiq_available():
        raise FileNotFoundError("Menagerie UR5e/Robotiq is missing; run tools/setup_menagerie.py")
    if device == "cuda":
        require_cuda()
    if int(graphed) == 1 and device != "cuda":
        raise RuntimeError("--graphed 1 requires --device cuda")
    if mode not in {"cycle", "grasp"}:
        raise ValueError("mode must be 'cycle' or 'grasp'")
    bundle = build_lab5_grasp_scene()
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    checker = GraspCollisionChecker(bundle)
    configs = compute_grasp_configs(analytical, checker)
    sim = make_lab34_sim(bundle, device)
    runtime = GraspRuntime(sim, analytical, bundle, graphed=graphed, record=record is not None)
    machine = GraspStateMachine(runtime, configs, checker)
    wall_t0 = time.perf_counter()
    result = machine.run(mode=mode)
    wall_s = time.perf_counter() - wall_t0
    backend = sim.metrics()
    n_steps = max(int(round(float(result["duration_s"]) / DT)), 1)
    lift_ok = float(result["lift_box_z"]) >= float(LAB5_BOX_A_POS[2] + LIFT_CLEARANCE_M)
    contact_ok = bool(result["contact_during_close"])
    if mode == "grasp":
        passed = bool(contact_ok and lift_ok and int(backend["overflow_count"]) == 0)
    else:
        passed = bool(contact_ok and lift_ok and result["transport_ok"] and int(backend["overflow_count"]) == 0)
    payload: dict[str, object] = {
        "lab": "lab_05_pick_place",
        "mode": mode,
        "device_requested": device,
        "device_name": backend.get("device_name", backend.get("backend_env", device)),
        "solver_mode": backend["solver_mode"],
        "overflow_count": int(backend["overflow_count"]),
        "graphed": int(graphed),
        "impratio": float(bundle.mj_model.opt.impratio),
        "cone": int(bundle.mj_model.opt.cone),
        "box_a": LAB5_BOX_A_POS.tolist(),
        "box_b": LAB5_BOX_B_POS.tolist(),
        "box_final_pos": np.asarray(result["box_final_pos"], dtype=np.float64).tolist(),
        "box_lateral_error_mm": float(result["box_lateral_error_mm"]),
        "place_tol_mm": PLACE_TOL_MM,
        "lift_box_z": float(result["lift_box_z"]),
        "contact_during_close": contact_ok,
        "transport_ok": bool(result["transport_ok"]),
        "q_pregrasp": configs.q_pregrasp.tolist(),
        "q_grasp": configs.q_grasp.tolist(),
        "q_preplace": configs.q_preplace.tolist(),
        "q_place": configs.q_place.tolist(),
        "duration_s": float(result["duration_s"]),
        "n_steps": int(n_steps),
        **sim_runtime_metrics(sim, n_steps, wall_s, int(result["ncon_max"])),
        "passed": passed,
    }
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            record,
            qpos=result["q"],
            ee=result["ee_pos"],
            box=result["box_pos"],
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
            "Lab 5 gate failed: "
            f"mode={mode}, contact={contact_ok}, lift_z={payload['lift_box_z']}, "
            f"lateral_mm={payload['box_lateral_error_mm']}"
        )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for Lab 5 pick-and-place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--mode", default="cycle", choices=("cycle", "grasp"))
    parser.add_argument("--graphed", type=int, default=0, choices=(0, 1))
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--render-mp4", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    payload = run_lab5(
        device=args.device,
        mode=args.mode,
        graphed=args.graphed,
        record=args.record,
        out_json=args.out_json,
        render_mp4=args.render_mp4,
    )
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
