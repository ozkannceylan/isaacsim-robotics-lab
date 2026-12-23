"""Kinematics parity tests against MuJoCo CPU on the primitive UR5e."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kinematics import (  # noqa: E402
    Q_HOME,
    fk_tool0,
    gravity_torque,
    jacobian_tool0,
    solve_ik,
)
from runtime import MODELS_DIR, resolve_mjcf_with_includes  # noqa: E402


def _load_robot() -> tuple[mujoco.MjModel, mujoco.MjData, int]:
    """Load the robot-only MJCF and return model, data, and tool site id."""
    xml = resolve_mjcf_with_includes(MODELS_DIR / "ur5e.xml")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_site"))
    return model, data, site_id


def _sample_configs() -> list[np.ndarray]:
    """Return a small set of joint configurations, including home."""
    rng = np.random.default_rng(4)
    samples = [Q_HOME.copy()]
    for _ in range(8):
        samples.append(rng.uniform(-1.2, 1.2, size=6))
    return samples


def test_fk_matches_mujoco_site() -> None:
    """Analytical tool FK matches MuJoCo site position within 0.1 mm."""
    model, data, site_id = _load_robot()
    for q in _sample_configs():
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        pos, _rot = fk_tool0(q)
        err = float(np.linalg.norm(pos - data.site_xpos[site_id]))
        assert err < 1e-4, f"FK error {err} m at q={q}"


def test_jacobian_matches_mujoco() -> None:
    """Analytical geometric Jacobian matches MuJoCo within 1e-3."""
    model, data, site_id = _load_robot()
    for q in _sample_configs():
        data.qpos[:6] = q
        data.qvel[:6] = 0.0
        mujoco.mj_forward(model, data)
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac_mj = np.vstack([jacp[:, :6], jacr[:, :6]])
        jac = np.asarray(jacobian_tool0(q), dtype=np.float64)
        err = float(np.max(np.abs(jac - jac_mj)))
        assert err < 1e-3, f"Jacobian error {err} at q={q}"


def test_gravity_torque_matches_mj_rne() -> None:
    """Gravity compensation matches ``mj_rne(..., flg_acc=0)`` within 0.1 Nm."""
    model, data, _site_id = _load_robot()
    for q in _sample_configs():
        data.qpos[:6] = q
        data.qvel[:6] = 0.0
        data.qacc[:6] = 0.0
        mujoco.mj_forward(model, data)
        tau_rne = np.zeros(model.nv)
        mujoco.mj_rne(model, data, 0, tau_rne)
        tau = np.asarray(gravity_torque(q), dtype=np.float64)
        err = float(np.max(np.abs(tau - tau_rne[:6])))
        assert err < 0.1, f"Gravity torque error {err} Nm at q={q}"


def test_solve_ik_reaches_cube_corner() -> None:
    """DLS IK reaches a reachable cube corner from home."""
    target = np.array([0.45, 0.0, 0.45], dtype=np.float64)
    q_sol, ok, err = solve_ik(target, q_init=Q_HOME, max_iter=120)
    assert ok
    assert err < 1e-3
    pos, _rot = fk_tool0(q_sol)
    assert float(np.linalg.norm(pos - target)) < 1e-3


def test_batched_jacobian_shape() -> None:
    """Batched Jacobian returns ``(N, 6, 6)``."""
    batch = np.stack([Q_HOME, Q_HOME + 0.1], axis=0)
    jac = np.asarray(jacobian_tool0(batch))
    assert jac.shape == (2, 6, 6)
