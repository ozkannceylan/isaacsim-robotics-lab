"""MJCF loading, include inlining, and CPU MuJoCo stability checks."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import mujoco
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from runtime import (  # noqa: E402
    MODELS_DIR,
    MujocoCpuBackend,
    resolve_device,
    resolve_mjcf_with_includes,
)


MODEL_FILES = (
    "ur5e.xml",
    "ur5e_probe.xml",
    "scene_table.xml",
    "scene_obstacles.xml",
)


def test_models_are_self_contained_primitives() -> None:
    """Every shipped MJCF loads and uses primitive geoms only."""
    for name in MODEL_FILES:
        xml = resolve_mjcf_with_includes(MODELS_DIR / name)
        assert "<include" not in xml
        assert "mesh" not in xml.lower()
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nq >= 6
        assert model.nu == 6


def test_robot_models_have_no_floor_plane() -> None:
    """Robot MJCFs omit the floor so Newton replication adds one ground."""
    for name in ("ur5e.xml", "ur5e_probe.xml"):
        text = (MODELS_DIR / name).read_text(encoding="utf-8")
        assert 'type="plane"' not in text


def test_scene_include_inlining_keeps_one_table() -> None:
    """Inlining keeps the table and expands the robot chain."""
    xml = resolve_mjcf_with_includes(MODELS_DIR / "scene_table.xml")
    assert "shoulder_pan_joint" in xml
    assert "table_top" in xml
    assert "probe_tip" in xml
    assert xml.count("<include") == 0


def test_cpu_backend_steps_without_nan() -> None:
    """A short torque-free rollout stays finite."""
    backend = MujocoCpuBackend(MODELS_DIR / "ur5e.xml", num_envs=1, add_ground=True)
    q = np.array([[-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]])
    backend.reset(q)
    for _ in range(20):
        backend.step(np.zeros((1, 6)))
    assert np.all(np.isfinite(backend.get_q()))
    assert np.all(np.isfinite(backend.get_ee_pos()))


def test_probe_force_is_zero_in_free_space() -> None:
    """Contact force is zero before the probe touches the table."""
    backend = MujocoCpuBackend(MODELS_DIR / "scene_table.xml", num_envs=1, add_ground=True)
    backend.reset(np.array([[-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]]))
    reading = backend.read_force()
    assert reading.ok
    assert reading.source == "mj_contactForce"
    assert float(reading.force_n[0]) == 0.0


def test_resolve_device_cpu_and_auto_fallback() -> None:
    """Device probing never raises when CUDA is absent."""
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}


def test_source_modules_parse() -> None:
    """Every runtime module is valid Python."""
    for path in sorted(SRC_DIR.glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
