"""Floating-base quaternion and angular-velocity maps at a non-identity pose."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.floating_base import (  # noqa: E402
    articulation_slices,
    mujoco_quat_to_newton,
    mujoco_to_newton_qpos,
    mujoco_to_newton_qvel,
    newton_quat_to_mujoco,
    newton_to_mujoco_qpos,
    newton_to_mujoco_qvel,
)

FREE_BODY_XML = """
<mujoco>
  <worldbody>
    <body name="payload" pos="0 0 1">
      <freejoint name="payload_free"/>
      <geom name="payload_geom" type="box" size="0.08 0.05 0.04" mass="1.2"/>
    </body>
    <body name="crate" pos="0.4 0 1">
      <freejoint name="crate_free"/>
      <geom name="crate_geom" type="box" size="0.05 0.05 0.05" mass="0.8"/>
    </body>
  </worldbody>
</mujoco>
"""


def _non_identity_state() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return MuJoCo qpos/qvel and the equivalent Newton joint_q at a tilted pose."""
    # 50 deg about Y, then a small X tilt: non-identity 3D orientation.
    quat_wxyz = np.array([0.8923991, 0.09904576, 0.36964381, 0.23911762], dtype=np.float64)
    quat_wxyz /= np.linalg.norm(quat_wxyz)
    qpos = np.array([0.12, -0.08, 0.91, *quat_wxyz], dtype=np.float64)
    qvel = np.array([0.25, -0.15, 0.05, 0.35, -0.22, 0.18], dtype=np.float64)
    joint_q = qpos.copy()
    joint_q[3:7] = mujoco_quat_to_newton(quat_wxyz)
    return qpos, qvel, joint_q


def test_quaternion_roundtrip_non_identity() -> None:
    """Newton xyzw and MuJoCo wxyz round-trip at a non-identity orientation."""
    qpos, _qvel, joint_q = _non_identity_state()
    assert float(np.max(np.abs(qpos[3:] - np.array([1.0, 0.0, 0.0, 0.0])))) > 0.2
    recovered = newton_to_mujoco_qpos(joint_q)
    assert float(np.max(np.abs(recovered - qpos))) < 1e-12
    assert float(np.max(np.abs(mujoco_to_newton_qpos(qpos) - joint_q))) < 1e-12
    quat_xyzw = mujoco_quat_to_newton(qpos[3:7])
    assert float(np.max(np.abs(newton_quat_to_mujoco(quat_xyzw) - qpos[3:7]))) < 1e-12


def test_world_body_angular_velocity_roundtrip() -> None:
    """World-frame and body-frame angular velocity round-trip with nonzero twist."""
    qpos, qvel_body, joint_q = _non_identity_state()
    rot = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, qpos[3:7])
    rot = rot.reshape(3, 3)
    omega_b = qvel_body[3:6]
    omega_w = rot @ omega_b
    assert float(np.linalg.norm(qvel_body[:3])) > 0.1
    assert float(np.linalg.norm(omega_w)) > 0.1
    joint_qd = qvel_body.copy()
    joint_qd[3:6] = omega_w
    mapped = newton_to_mujoco_qvel(joint_q, joint_qd)
    assert float(np.max(np.abs(mapped - qvel_body))) < 1e-12
    back = mujoco_to_newton_qvel(qpos, mapped)
    assert float(np.max(np.abs(back - joint_qd))) < 1e-12
    # Body-frame MuJoCo omega must match the free-joint angular velocity.
    model = mujoco.MjModel.from_xml_string(FREE_BODY_XML)
    data = mujoco.MjData(model)
    data.qpos[:7] = qpos
    data.qvel[:6] = qvel_body
    mujoco.mj_forward(model, data)
    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload"))
    # cvel is [ang(world); lin(world)] at the CoM; rotate angular part into the body.
    omega_world_sim = data.cvel[body_id, :3]
    assert float(np.max(np.abs(rot.T @ omega_world_sim - omega_b))) < 1e-6


def test_multi_freejoint_slices_and_roundtrip() -> None:
    """Two free bodies keep independent 7/6 slices and convert independently."""
    model = mujoco.MjModel.from_xml_string(FREE_BODY_XML)
    slices = articulation_slices(model)
    free = [item for item in slices if item.nq == 7]
    assert len(free) == 2
    assert {item.nq for item in free} == {7}
    assert {item.nv for item in free} == {6}
    qpos, qvel, _joint_q = _non_identity_state()
    full_q = np.concatenate([qpos, qpos + np.array([0.3, 0.1, -0.05, 0, 0, 0, 0])])
    full_q[10:14] /= np.linalg.norm(full_q[10:14])
    full_v = np.concatenate([qvel, qvel * 0.5])
    newton_q = mujoco_to_newton_qpos(full_q, slices)
    newton_v = mujoco_to_newton_qvel(full_q, full_v, slices)
    assert float(np.max(np.abs(newton_to_mujoco_qpos(newton_q, slices) - full_q))) < 1e-12
    assert float(np.max(np.abs(newton_to_mujoco_qvel(newton_q, newton_v, slices) - full_v))) < 1e-12
