"""Newton-only checks. Skipped when Newton is not installed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

newton = pytest.importorskip("newton")

from kinematics import Q_HOME, fk_tool0, home_rotation, solve_ik  # noqa: E402
from runtime import MODELS_DIR, NewtonBackend  # noqa: E402


def _newton_device() -> tuple[str, bool]:
    """Prefer CUDA Warp; fall back to the single-world CPU solver."""
    try:
        from runtime import resolve_device

        if resolve_device("auto") == "cuda":
            return "cuda", False
    except RuntimeError:
        pass
    return "cpu", True


def test_newton_two_env_joint_shape_and_tool_pose() -> None:
    """Two replicated worlds expose 12 joint coordinates and matching tool poses."""
    device, use_cpu = _newton_device()
    if use_cpu:
        pytest.skip("Newton CPU solver is single-world; N=2 needs CUDA")
    backend = NewtonBackend(
        MODELS_DIR / "ur5e.xml", num_envs=2, device=device, use_cpu_solver=use_cpu
    )
    q = backend.get_q()
    assert q.shape == (2, 6)
    assert np.asarray(backend.state_0.joint_q.numpy()).reshape(-1).shape == (12,)
    ee = backend.get_ee_pos()
    fk, _rot = fk_tool0(q)
    assert float(np.max(np.abs(ee - fk))) < 1e-3


def test_newton_probe_contact_force_is_positive() -> None:
    """A pressed probe reports a positive force from synced contact data."""
    device, use_cpu = _newton_device()
    backend = NewtonBackend(
        MODELS_DIR / "scene_table.xml", num_envs=1, device=device, use_cpu_solver=use_cpu
    )
    q, ok, _err = solve_ik(
        np.array([0.40, -0.12, 0.175]),
        q_init=Q_HOME,
        rot_des=home_rotation(),
        max_iter=120,
    )
    assert ok
    backend.reset(q)
    for _ in range(20):
        backend.step(np.zeros((1, 6)))
    reading = backend.read_force()
    assert reading.ok
    assert reading.source in {"mjw_data", "mj_contactForce"}
    assert float(reading.force_n[0]) > 0.5


def test_newton_colliding_pose_reports_obstacle_contacts() -> None:
    """A pose driven into an obstacle reports a positive contact count."""
    device, use_cpu = _newton_device()
    backend = NewtonBackend(
        MODELS_DIR / "scene_obstacles.xml", num_envs=1, device=device, use_cpu_solver=use_cpu
    )
    # Fold the arm toward the first obstacle neighborhood; the exact IK is
    # unnecessary because the assertion only needs some robot-obstacle contact.
    q = np.array([[0.2, -0.4, 1.2, -1.2, -1.2, 0.0]], dtype=np.float64)
    backend.reset(q)
    # Search a few nearby poses if the seed itself is still clear.
    found = backend.obstacle_contact_count()
    if found == 0:
        for pan in np.linspace(-0.4, 1.2, 8):
            backend.reset(np.array([pan, -0.2, 1.4, -1.0, -1.4, 0.0]))
            found = backend.obstacle_contact_count()
            if found > 0:
                break
    assert found > 0


def test_viewer_gl_one_frame(tmp_path: Path) -> None:
    """One headless ViewerGL frame can be captured when rendering is available."""
    viewer_mod = pytest.importorskip("newton.viewer")
    if not hasattr(viewer_mod, "ViewerGL"):
        pytest.skip("ViewerGL is unavailable")
    from capture import HeadlessRecorder

    device, use_cpu = _newton_device()
    backend = NewtonBackend(MODELS_DIR / "ur5e.xml", num_envs=1, device=device, use_cpu_solver=use_cpu)
    recorder = HeadlessRecorder(tmp_path / "frames", width=320, height=180, num_envs=1)
    model, _solver, state = backend.newton_handles()
    path = recorder.capture(
        model,
        state,
        sim_time=0.0,
        metric_label="smoke",
        metric_value="1",
    )
    recorder.close()
    assert path.is_file()
