"""Floating-base layout helpers and Newton <-> MuJoCo state maps."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ArticulationSlice:
    """Contiguous ``(nq, nv, nu)`` slice for one articulation or free body."""

    name: str
    qpos_adr: int
    nq: int
    dof_adr: int
    nv: int
    actuator_ids: tuple[int, ...]

    @property
    def nu(self) -> int:
        """Number of actuators in this slice."""
        return len(self.actuator_ids)


def _joint_nq_nv(jtype: int) -> tuple[int, int]:
    """Return ``(nq, nv)`` for a MuJoCo joint type."""
    if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
        return 7, 6
    if jtype == int(mujoco.mjtJoint.mjJNT_BALL):
        return 4, 3
    return 1, 1


def articulation_slices(mj_model: mujoco.MjModel) -> list[ArticulationSlice]:
    """Return one slice per free joint, plus a robot slice for remaining DOFs."""
    slices: list[ArticulationSlice] = []
    robot_joints: list[int] = []
    for joint_id in range(int(mj_model.njnt)):
        jtype = int(mj_model.jnt_type[joint_id])
        nq, nv = _joint_nq_nv(jtype)
        qadr = int(mj_model.jnt_qposadr[joint_id])
        dadr = int(mj_model.jnt_dofadr[joint_id])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            body_id = int(mj_model.jnt_bodyid[joint_id])
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"free_{joint_id}"
            slices.append(ArticulationSlice(name, qadr, nq, dadr, nv, ()))
        else:
            robot_joints.append(joint_id)
    if robot_joints:
        first = robot_joints[0]
        qadr = int(mj_model.jnt_qposadr[first])
        dadr = int(mj_model.jnt_dofadr[first])
        nq = 0
        nv = 0
        joint_set = set(robot_joints)
        for joint_id in robot_joints:
            j_nq, j_nv = _joint_nq_nv(int(mj_model.jnt_type[joint_id]))
            nq += j_nq
            nv += j_nv
        actuators = tuple(
            i
            for i in range(int(mj_model.nu))
            if int(mj_model.actuator_trnid[i, 0]) in joint_set
        )
        slices.insert(0, ArticulationSlice("robot", qadr, nq, dadr, nv, actuators))
    return slices


def newton_quat_to_mujoco(quat_xyzw: np.ndarray) -> np.ndarray:
    """Map Newton ``(x, y, z, w)`` to MuJoCo ``(w, x, y, z)``."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def mujoco_quat_to_newton(quat_wxyz: np.ndarray) -> np.ndarray:
    """Map MuJoCo ``(w, x, y, z)`` to Newton ``(x, y, z, w)``."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _free_slices(nq: int, slices: list[ArticulationSlice] | None) -> list[ArticulationSlice]:
    """Return free-joint slices, or a single free body when ``nq == 7``."""
    if slices is not None:
        return [item for item in slices if item.nq == 7]
    if nq == 7:
        return [ArticulationSlice("free", 0, 7, 0, 6, ())]
    return []


def newton_to_mujoco_qpos(joint_q: np.ndarray, slices: list[ArticulationSlice] | None = None) -> np.ndarray:
    """Convert Newton ``joint_q`` free-joint quaternions into MuJoCo ``qpos``."""
    qpos = np.asarray(joint_q, dtype=np.float64).copy().reshape(-1)
    for item in _free_slices(qpos.size, slices):
        start = item.qpos_adr
        qpos[start + 3 : start + 7] = newton_quat_to_mujoco(qpos[start + 3 : start + 7])
    return qpos


def mujoco_to_newton_qpos(qpos: np.ndarray, slices: list[ArticulationSlice] | None = None) -> np.ndarray:
    """Convert MuJoCo ``qpos`` free-joint quaternions into Newton ``joint_q``."""
    joint_q = np.asarray(qpos, dtype=np.float64).copy().reshape(-1)
    for item in _free_slices(joint_q.size, slices):
        start = item.qpos_adr
        joint_q[start + 3 : start + 7] = mujoco_quat_to_newton(joint_q[start + 3 : start + 7])
    return joint_q


def _rot_from_mujoco_quat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Rotation matrix ``R_WB`` from a MuJoCo quaternion."""
    rot = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, np.asarray(quat_wxyz, dtype=np.float64).reshape(4))
    return rot.reshape(3, 3)


def newton_to_mujoco_qvel(
    joint_q: np.ndarray,
    joint_qd: np.ndarray,
    slices: list[ArticulationSlice] | None = None,
) -> np.ndarray:
    """Map Newton world-frame free-joint angular velocity into the body frame."""
    q = np.asarray(joint_q, dtype=np.float64).reshape(-1)
    qd = np.asarray(joint_qd, dtype=np.float64).copy().reshape(-1)
    for item in _free_slices(q.size, slices):
        rot = _rot_from_mujoco_quat(newton_quat_to_mujoco(q[item.qpos_adr + 3 : item.qpos_adr + 7]))
        omega_w = qd[item.dof_adr + 3 : item.dof_adr + 6].copy()
        qd[item.dof_adr + 3 : item.dof_adr + 6] = rot.T @ omega_w
    return qd


def mujoco_to_newton_qvel(
    qpos: np.ndarray,
    qvel: np.ndarray,
    slices: list[ArticulationSlice] | None = None,
) -> np.ndarray:
    """Map MuJoCo body-frame free-joint angular velocity into the world frame."""
    q = np.asarray(qpos, dtype=np.float64).reshape(-1)
    qd = np.asarray(qvel, dtype=np.float64).copy().reshape(-1)
    for item in _free_slices(q.size, slices):
        rot = _rot_from_mujoco_quat(q[item.qpos_adr + 3 : item.qpos_adr + 7])
        omega_b = qd[item.dof_adr + 3 : item.dof_adr + 6].copy()
        qd[item.dof_adr + 3 : item.dof_adr + 6] = rot @ omega_b
    return qd
