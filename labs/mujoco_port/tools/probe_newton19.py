#!/usr/bin/env python3
"""Probe Newton 1.9 APIs and write ``docs/newton_19_probe.json``."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
SHARED_PARENT = LAB_DIR
if str(SHARED_PARENT) not in sys.path:
    sys.path.insert(0, str(SHARED_PARENT))

from shared.runtime import NewtonSim, require_cuda  # noqa: E402
from shared.scenes import (  # noqa: E402
    build_two_link_scene,
    build_ur5e_scene,
    menagerie_available,
    menagerie_dir,
)


def _device() -> str:
    """Prefer CUDA; otherwise use the explicit Newton CPU solver."""
    try:
        require_cuda()
        return "cuda"
    except RuntimeError:
        return "newton-cpu"


def _ctrl_direct_probe(device: str) -> dict[str, object]:
    """Step a torque two-link scene through ``control.mujoco.ctrl``."""
    bundle = build_two_link_scene(torque_mode=True)
    sim = NewtonSim(bundle, device=device)
    ctrl_source = None
    model = sim.newton_model
    mujoco_ns = getattr(model, "mujoco", None)
    if mujoco_ns is not None and hasattr(mujoco_ns, "ctrl_source"):
        ctrl_source = np.asarray(mujoco_ns.ctrl_source.numpy()).reshape(-1).tolist()
    sim.step(np.array([0.2, -0.1], dtype=np.float64))
    qpos = sim.get_qpos()
    return {
        "ctrl_direct": True,
        "ctrl_source": ctrl_source,
        "qpos_after_step": qpos.tolist(),
        "solver_mode": sim.solver_mode,
        "overflow_count": sim.overflow_count,
        "finite": bool(np.all(np.isfinite(qpos))),
    }


def _menagerie_probe(device: str) -> dict[str, object]:
    """Record Menagerie class names and free-space contact counts."""
    if not menagerie_available():
        return {"present": False}
    root = menagerie_dir()
    out: dict[str, object] = {"present": True, "dir": str(root)}
    bundle = build_ur5e_scene(root, torque_mode=False)
    out["ur5e_visual_classes"] = list(bundle.visual_classes)
    out["ur5e_collider_classes"] = list(bundle.collider_classes)
    sim = NewtonSim(bundle, device=device)
    home = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    sim.reset(home)
    mj_data = sim.solver.mj_data
    out["ur5e_free_space_ncon"] = int(mj_data.ncon)
    out["ur5e_solver_mode"] = sim.solver_mode
    for name, rel in (("robotiq", "robotiq_2f85/2f85.xml"), ("g1", "unitree_g1/g1.xml")):
        xml_path = root / rel
        out[f"{name}_xml"] = xml_path.is_file()
        if xml_path.is_file():
            import mujoco

            spec = mujoco.MjSpec.from_file(str(xml_path))
            from shared.scenes import collect_geom_classes

            visual, collider = collect_geom_classes(spec)
            out[f"{name}_visual_classes"] = list(visual)
            out[f"{name}_collider_classes"] = list(collider)
    return out


def _freejoint_probe() -> dict[str, object]:
    """Record MuJoCo free-joint qvel layout used by the floating-base bridge."""
    import mujoco

    xml = """
    <mujoco>
      <worldbody>
        <body name="box" pos="0 0 1">
          <freejoint name="box_free"/>
          <geom type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:] = np.array([0.1, -0.2, 0.8, 0.9238795, 0.0, 0.3826834, 0.0])
    data.qvel[:] = np.array([0.3, -0.1, 0.05, 0.2, -0.4, 0.1])
    mujoco.mj_forward(model, data)
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "qpos": data.qpos.tolist(),
        "qvel": data.qvel.tolist(),
        "note": "MuJoCo free-joint qvel angular part is body frame; Newton joint_qd is mapped in floating_base.py",
    }


def _eq_active_probe(device: str) -> dict[str, object]:
    """Record equality-activation buffer dtype and shape when exposed."""
    bundle = build_two_link_scene(torque_mode=True)
    sim = NewtonSim(bundle, device=device)
    mjw_data = getattr(sim.solver, "mjw_data", None)
    mj_data = getattr(sim.solver, "mj_data", None)
    payload: dict[str, object] = {"solver_mode": sim.solver_mode}
    if mjw_data is not None and hasattr(mjw_data, "eq_active"):
        arr = mjw_data.eq_active
        payload["source"] = "mjw_data.eq_active"
        payload["dtype"] = str(getattr(arr, "dtype", type(arr)))
        payload["shape"] = list(np.asarray(arr.numpy()).shape) if hasattr(arr, "numpy") else None
    elif mj_data is not None and hasattr(mj_data, "eq_active"):
        payload["source"] = "mj_data.eq_active"
        payload["dtype"] = str(mj_data.eq_active.dtype)
        payload["shape"] = list(mj_data.eq_active.shape)
    else:
        payload["source"] = "missing"
    return payload


def _timing_probe(device: str) -> dict[str, object]:
    """Compare ungraphed Newton steps with optional ``wp.ScopedCapture``."""
    import warp as wp

    bundle = build_two_link_scene(torque_mode=True)
    sim = NewtonSim(bundle, device=device)
    ctrl = np.zeros(bundle.mj_model.nu)
    for _ in range(5):
        sim.step(ctrl)
    t0 = time.perf_counter()
    for _ in range(50):
        sim.step(ctrl)
    ungraphed_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    graphed_ms = None
    capture_error = None
    if device == "cuda":
        try:
            with wp.ScopedCapture() as capture:
                sim.solver.step(sim.state_0, sim.state_1, sim.control, sim.contacts, sim.dt)
            graph = capture.graph
            t1 = time.perf_counter()
            for _ in range(50):
                wp.capture_launch(graph)
            graphed_ms = (time.perf_counter() - t1) * 1000.0 / 50.0
        except Exception as exc:
            capture_error = str(exc)
    return {
        "ungraphed_step_ms": ungraphed_ms,
        "graphed_step_ms": graphed_ms,
        "capture_error": capture_error,
        "solver_mode": sim.solver_mode,
    }


def main() -> int:
    """Run all probes and write the JSON document."""
    device = _device()
    payload = {
        "device_requested": device,
        "cuda_available": device == "cuda",
        "ctrl_direct": _ctrl_direct_probe(device),
        "menagerie": _menagerie_probe(device),
        "freejoint": _freejoint_probe(),
        "eq_active": _eq_active_probe(device),
        "timing": _timing_probe(device),
        "note": "CPU probe results do not certify CUDA parity (LL-isaacsim-robotics-lab-004).",
    }
    out = LAB_DIR / "docs" / "newton_19_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
