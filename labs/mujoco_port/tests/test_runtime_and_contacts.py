"""Runtime parity, contact wrenches, CUDA fail-loud, and optional Menagerie gates."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.contacts import extract_contact_wrenches  # noqa: E402
from shared.runtime import CpuMuJoCoSim, NewtonSim, require_cuda  # noqa: E402
from shared.scenes import build_two_link_scene, build_ur5e_scene, menagerie_available  # noqa: E402




def _newton_available() -> bool:
    try:
        import newton  # noqa: F401

        return True
    except ImportError:
        return False


def _cuda_available() -> bool:
    try:
        require_cuda()
        return True
    except RuntimeError:
        return False


def test_third_party_and_cache_are_gitignored() -> None:
    """Menagerie assets and scene caches stay out of git."""
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "third_party/" in text
    assert "labs/mujoco_port/.cache/" in text


def test_setup_menagerie_check_documents_missing_or_present() -> None:
    """``setup_menagerie.py --check`` is a documented offline validation command."""
    script = LAB_DIR / "tools" / "setup_menagerie.py"
    result = subprocess.run(
        [sys.executable, str(script), "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    if menagerie_available():
        assert result.returncode == 0
        assert "passed" in result.stdout
    else:
        assert result.returncode != 0


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_cuda_request_fails_loudly_without_fallback() -> None:
    """``device='cuda'`` raises when Warp CUDA is unavailable."""
    if _cuda_available():
        pytest.skip("CUDA is present; fail-loud path is covered on CPU CI")
    bundle = build_two_link_scene(torque_mode=True)
    with pytest.raises(RuntimeError, match="CUDA"):
        NewtonSim(bundle, device="cuda")


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_two_link_newton_cpu_matches_mujoco_cpu() -> None:
    """Newton CPU and MuJoCo CPU stay aligned on the two-link torque scene."""
    bundle = build_two_link_scene(torque_mode=True)
    cpu = CpuMuJoCoSim(bundle)
    newton_sim = NewtonSim(bundle, device="newton-cpu")
    qpos = bundle.mj_model.qpos0.copy()
    cpu.reset(qpos)
    newton_sim.reset(qpos)
    ctrl = np.array([0.12, -0.08], dtype=np.float64)
    for _ in range(25):
        cpu.step(ctrl)
        newton_sim.step(ctrl)
    err = float(np.max(np.abs(cpu.get_qpos() - newton_sim.get_qpos())))
    assert err < 1e-5
    assert cpu.metrics()["solver_mode"] == "mujoco_cpu"
    assert newton_sim.metrics()["solver_mode"] == "newton_cpu"
    assert cpu.overflow_count == 0
    assert newton_sim.overflow_count == 0


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_contact_box_drop_force_parity() -> None:
    """A dropped box reports matching world-Z pad force within 0.1 N."""
    bundle = build_two_link_scene(torque_mode=True)
    cpu = CpuMuJoCoSim(bundle)
    newton_sim = NewtonSim(bundle, device="newton-cpu")
    qpos = bundle.mj_model.qpos0.copy()
    qpos[2:5] = np.array([0.85, 0.0, 0.20])
    cpu.reset(qpos)
    newton_sim.reset(qpos)
    for _ in range(90):
        cpu.step(np.zeros(bundle.mj_model.nu))
        newton_sim.step(np.zeros(bundle.mj_model.nu))
    cpu_w = extract_contact_wrenches(cpu, "drop_box_geom", "drop_pad")
    newton_w = extract_contact_wrenches(newton_sim, "drop_box_geom", "drop_pad")
    assert cpu_w["ncon_pair"] >= 1
    assert newton_w["ncon_pair"] >= 1
    assert abs(cpu_w["fz"] - newton_w["fz"]) < 0.1
    assert cpu_w["overflow_count"] == 0
    assert newton_w["overflow_count"] == 0
    assert cpu_w["solver_mode"] == "mujoco_cpu"
    assert newton_w["solver_mode"] == "newton_cpu"


@pytest.mark.skipif(not _cuda_available(), reason="CUDA Warp is unavailable")
def test_cuda_two_link_overflow_zero() -> None:
    """Laptop CUDA gate: Warp solver runs with ``solver_mode=mujoco_warp``."""
    bundle = build_two_link_scene(torque_mode=True)
    sim = NewtonSim(bundle, device="cuda")
    sim.step(np.array([0.05, -0.02]))
    metrics = sim.metrics()
    assert metrics["solver_mode"] == "mujoco_warp"
    assert metrics["overflow_count"] == 0


@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_menagerie_ur5e_free_space_ncon_zero() -> None:
    """Real Menagerie UR5e free-space self-collision count is zero."""
    bundle = build_ur5e_scene()
    assert "visual" in bundle.visual_classes
    assert "collision" in bundle.collider_classes
    assert "eef_collision" in bundle.collider_classes
    home = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    cpu = CpuMuJoCoSim(bundle)
    cpu.reset(home)
    assert int(cpu.data.ncon) == 0
    newton_sim = NewtonSim(bundle, device="newton-cpu")
    newton_sim.reset(home)
    assert int(newton_sim.solver.mj_data.ncon) == 0
    assert newton_sim.overflow_count == 0
