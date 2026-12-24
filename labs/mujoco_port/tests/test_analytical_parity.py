"""Analytical MuJoCo 4.1.0 parity on the two-link arm and optional UR5e."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.analytical import AnalyticalModel  # noqa: E402
from shared.scenes import build_two_link_scene, build_ur5e_scene, menagerie_available  # noqa: E402


def _two_link() -> tuple[AnalyticalModel, str]:
    bundle = build_two_link_scene(torque_mode=True)
    return AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id), "end_effector"


def _sample_two_link() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    model = build_two_link_scene(torque_mode=True).mj_model
    rng = np.random.default_rng(7)
    samples = []
    for _ in range(5):
        q = model.qpos0.copy()
        q[:2] = rng.uniform(-1.0, 1.0, size=2)
        v = np.zeros(model.nv)
        v[:2] = rng.uniform(-0.8, 0.8, size=2)
        acc = np.zeros(model.nv)
        acc[:2] = rng.uniform(-1.5, 1.5, size=2)
        samples.append((q, v, acc))
    return samples


def test_mass_matrix_uses_mj_fullm_and_includes_armature() -> None:
    """``mj_fullM`` matches 0.5 v^T M v and armature contributes to inertia."""
    analytical, _site = _two_link()
    assert not hasattr(analytical.data, "qM")
    q, v, _acc = _sample_two_link()[0]
    mass = analytical.mass_matrix(q)
    dst = np.zeros_like(mass)
    data = mujoco.MjData(analytical.model)
    data.qpos[:] = q
    mujoco.mj_forward(analytical.model, data)
    mujoco.mj_fullM(analytical.model, data, dst)
    assert float(np.max(np.abs(mass - dst))) < 1e-12
    ke = analytical.kinetic_energy(q, v)
    assert abs(ke - 0.5 * float(v @ mass @ v)) < 1e-9
    armature = np.asarray(analytical.model.dof_armature)
    assert float(np.min(armature[:2])) > 0.0
    assert float(mass[0, 0]) > float(armature[0])


def test_bias_and_inverse_dynamics_include_armature() -> None:
    """Bias matches ``mj_rne`` and inverse dynamics keeps ``dof_armature * qacc``."""
    analytical, _site = _two_link()
    for q, v, acc in _sample_two_link():
        bias = analytical.bias_forces(q, v)
        data = mujoco.MjData(analytical.model)
        data.qpos[:] = q
        data.qvel[:] = v
        mujoco.mj_forward(analytical.model, data)
        ref = np.zeros(analytical.model.nv)
        mujoco.mj_rne(analytical.model, data, 0, ref)
        assert float(np.max(np.abs(bias - ref))) < 1e-9
        tau = analytical.inverse_dynamics(q, v, acc)
        mass = analytical.mass_matrix(q)
        assert float(np.max(np.abs(tau - (mass @ acc + bias)))) < 1e-12
        raw = np.zeros(analytical.model.nv)
        data.qacc[:] = acc
        mujoco.mj_rne(analytical.model, data, 1, raw)
        armature_term = np.asarray(analytical.model.dof_armature) * acc
        # Raw mj_rne(..., flg_acc=1) omits armature; the engine must restore it.
        assert float(np.max(np.abs((tau - raw) - armature_term))) < 1e-6


def test_site_jacobian_matches_finite_difference() -> None:
    """Site Jacobian linear rows match a central difference of FK."""
    analytical, site = _two_link()
    q, v, _acc = _sample_two_link()[1]
    jac = analytical.site_jacobian(q, site)
    dt = 1e-6
    jac_fd = np.zeros_like(jac)
    for i in range(2):
        dq = np.zeros_like(q)
        dq[i] = dt
        pos_p, _ = analytical.fk_site(q + dq, site)
        pos_m, _ = analytical.fk_site(q - dq, site)
        jac_fd[:3, i] = (pos_p - pos_m) / (2.0 * dt)
    assert float(np.max(np.abs(jac[:3, :2] - jac_fd[:3, :2]))) < 1e-5


def test_site_jacobian_dot_qvel_matches_integrate_central_difference() -> None:
    """``J_dot @ v`` matches ``mj_integratePos`` central differences.

    ``site_jacobian_dot_qvel`` calls ``mj_rnePostConstraint`` and therefore
    adds ``model.opt.gravity``. Skipping that add misses the finite-difference
    target by the gravity vector.
    """
    analytical, site = _two_link()
    q, v, _acc = _sample_two_link()[2]
    dt = 1e-6
    q_plus = q.copy()
    q_minus = q.copy()
    mujoco.mj_integratePos(analytical.model, q_plus, v, dt)
    mujoco.mj_integratePos(analytical.model, q_minus, v, -dt)
    jac_plus = analytical.site_jacobian(q_plus, site)
    jac_minus = analytical.site_jacobian(q_minus, site)
    fd = ((jac_plus - jac_minus) / (2.0 * dt)) @ v
    pred = analytical.site_jacobian_dot_qvel(q, v, site)
    assert float(np.max(np.abs(pred - fd))) < 5e-4
    gravity_skipped = pred.copy()
    gravity_skipped[:3] -= analytical.model.opt.gravity
    assert float(np.max(np.abs(gravity_skipped - fd))) > 1.0


def test_com_uses_robot_root_not_world() -> None:
    """Subtree CoM and Jacobian use ``robot_root_body_id``, never body 0."""
    analytical, _site = _two_link()
    q = analytical.model.qpos0.copy()
    com = analytical.com_position(q)
    jac = analytical.com_jacobian(q)
    data = mujoco.MjData(analytical.model)
    data.qpos[:] = q
    mujoco.mj_kinematics(analytical.model, data)
    mujoco.mj_comPos(analytical.model, data)
    assert analytical.robot_root_body_id != 0
    assert float(np.max(np.abs(com - data.subtree_com[analytical.robot_root_body_id]))) < 1e-12
    world_jac = np.zeros((3, analytical.model.nv))
    mujoco.mj_jacSubtreeCom(analytical.model, data, world_jac, 0)
    root_jac = np.zeros((3, analytical.model.nv))
    mujoco.mj_jacSubtreeCom(analytical.model, data, root_jac, analytical.robot_root_body_id)
    assert float(np.max(np.abs(jac - root_jac))) < 1e-12
    # Free-body CoM motion makes the world Jacobian differ from the robot root.
    assert float(np.max(np.abs(world_jac - root_jac))) > 1e-6


def test_check_collision_reports_drop_box_pad_pairs() -> None:
    """A penetrating drop box reports pad contacts with geom names."""
    analytical, _site = _two_link()
    q = analytical.model.qpos0.copy()
    n_free, pairs_free = analytical.check_collision(q)
    assert n_free == 0
    assert pairs_free == []
    q[2:5] = np.array([0.85, 0.0, 0.04])
    ncon, pairs = analytical.check_collision(q)
    assert ncon >= 1
    assert all({"drop_box_geom", "drop_pad"} == set(pair) for pair in pairs)


@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
def test_ur5e_analytical_and_free_space_collision() -> None:
    """Real Menagerie UR5e mass, Jacobian-dot, and free-space ``ncon == 0``."""
    bundle = build_ur5e_scene()
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    v = np.array([0.2, -0.1, 0.15, 0.05, -0.07, 0.03])
    mass = analytical.mass_matrix(q)
    assert mass.shape == (6, 6)
    assert float(np.min(np.linalg.eigvalsh(mass))) > 0.0
    jac = analytical.site_jacobian(q, "attachment_site")
    assert jac.shape == (6, 6)
    dt = 1e-6
    q_plus = q.copy()
    q_minus = q.copy()
    mujoco.mj_integratePos(analytical.model, q_plus, v, dt)
    mujoco.mj_integratePos(analytical.model, q_minus, v, -dt)
    fd = ((analytical.site_jacobian(q_plus, "attachment_site") - analytical.site_jacobian(q_minus, "attachment_site")) / (2.0 * dt)) @ v
    pred = analytical.site_jacobian_dot_qvel(q, v, "attachment_site")
    assert float(np.max(np.abs(pred - fd))) < 2e-3
    ncon, _pairs = analytical.check_collision(q)
    assert ncon == 0
    xml = bundle.xml_path.read_text(encoding="utf-8")
    assert "<default>" in xml
    assert "meshdir=" not in xml
    assert ".obj" in xml
