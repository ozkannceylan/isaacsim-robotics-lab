"""Analytical UR5e kinematics and gravity matching the primitive MJCF chain.

The math is NumPy. Torch tensors are accepted and copied to the host.
All transforms are copied from ``models/ur5e.xml``. No Pinocchio dependency.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch

NUM_JOINTS = 6
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)
DENSITY = 800.0
TORQUE_LIMIT = 180.0

JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

Q_HOME = np.array(
    [-math.pi / 2.0, -math.pi / 2.0, math.pi / 2.0, -math.pi / 2.0, -math.pi / 2.0, 0.0],
    dtype=np.float64,
)

# Body chain copied from ur5e.xml: (name, pos, euler_xyz, has_hinge).
_CHAIN: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], bool], ...] = (
    ("base", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ("shoulder", (0.0, 0.0, 0.1625), (0.0, 0.0, 0.0), True),
    ("upper_arm", (0.0, 0.0, 0.0), (1.57079632679, 0.0, 0.0), True),
    ("forearm", (-0.425, 0.0, 0.0), (0.0, 0.0, 0.0), True),
    ("wrist_1", (-0.3922, 0.0, 0.1333), (0.0, 0.0, 0.0), True),
    ("wrist_2", (0.0, 0.0, 0.0997), (1.57079632679, 0.0, 0.0), True),
    ("wrist_3", (0.0, 0.0, 0.0996), (-1.57079632679, 0.0, 0.0), True),
    ("tool0", (0.0, 0.0, 0.135), (0.0, 0.0, 0.0), False),
)


def _as_batch(q: np.ndarray | torch.Tensor) -> tuple[np.ndarray, bool]:
    """Return ``q`` as a float64 array of shape ``[N, 6]`` and a squeeze flag."""
    if isinstance(q, torch.Tensor):
        arr = q.detach().cpu().numpy()
    else:
        arr = np.asarray(q, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != NUM_JOINTS:
            raise ValueError(f"Expected 6 joint angles, got shape {arr.shape}")
        return arr.reshape(1, NUM_JOINTS), True
    if arr.ndim == 2 and arr.shape[1] == NUM_JOINTS:
        return arr.astype(np.float64, copy=False), False
    raise ValueError(f"Expected q shape (6,) or (N, 6), got {arr.shape}")


def _rot_x(angle: float) -> np.ndarray:
    """Rotation matrix about X."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    """Rotation matrix about Y."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    """Rotation matrix about Z."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _euler_xyz(euler: Iterable[float]) -> np.ndarray:
    """MuJoCo default eulerseq ``xyz``: Rx @ Ry @ Rz."""
    ex, ey, ez = (float(v) for v in euler)
    return _rot_x(ex) @ _rot_y(ey) @ _rot_z(ez)


def _capsule_mass(radius: float, length: float, density: float = DENSITY) -> float:
    """Mass of a MuJoCo capsule (cylinder + two hemispheres)."""
    volume = math.pi * radius * radius * length + (4.0 / 3.0) * math.pi * radius**3
    return density * volume


def _cylinder_mass(radius: float, half_height: float, density: float = DENSITY) -> float:
    """Mass of a MuJoCo cylinder."""
    return density * math.pi * radius * radius * (2.0 * half_height)


def _box_mass(half_extents: tuple[float, float, float], density: float = DENSITY) -> float:
    """Mass of a MuJoCo box given half-extents."""
    sx, sy, sz = half_extents
    return density * (2.0 * sx) * (2.0 * sy) * (2.0 * sz)


def _body_inertial_properties() -> dict[str, tuple[float, np.ndarray]]:
    """Mass and local COM for each MJCF body, using density 800."""
    forearm_len = math.sqrt(0.3922**2 + 0.1333**2)
    return {
        "base": (_cylinder_mass(0.09, 0.06), np.array([0.0, 0.0, 0.0])),
        "shoulder": (_box_mass((0.06, 0.06, 0.09)), np.array([0.0, 0.0, 0.0])),
        "upper_arm": (_capsule_mass(0.055, 0.425), np.array([-0.2125, 0.0, 0.0])),
        "forearm": (
            _capsule_mass(0.05, forearm_len),
            np.array([-0.1961, 0.0, 0.06665]),
        ),
        "wrist_1": (_capsule_mass(0.045, 0.0997), np.array([0.0, 0.0, 0.04985])),
        "wrist_2": (_capsule_mass(0.04, 0.0996), np.array([0.0, 0.0, 0.0498])),
        "wrist_3": (_capsule_mass(0.035, 0.135), np.array([0.0, 0.0, 0.0675])),
        "tool0": (_box_mass((0.015, 0.015, 0.0675)), np.array([0.0, 0.0, 0.0])),
    }


_BODY_INERTIA = _body_inertial_properties()


def _forward_frames(
    q: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Compute body transforms, joint origins, and world joint axes for one ``q``.

    Returns:
        body_T: Mapping of body name to 4x4 world transform after the joint rotation.
        origins: Joint origins in world frame, shape ``(6, 3)``.
        axes: Joint axes in world frame, shape ``(6, 3)``.
    """
    transform = np.eye(4, dtype=np.float64)
    body_t: dict[str, np.ndarray] = {}
    origins = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
    axes = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
    joint_index = 0
    for name, pos, euler, has_joint in _CHAIN:
        body = np.eye(4, dtype=np.float64)
        body[:3, :3] = _euler_xyz(euler)
        body[:3, 3] = np.asarray(pos, dtype=np.float64)
        transform = transform @ body
        if has_joint:
            origins[joint_index] = transform[:3, 3]
            axes[joint_index] = transform[:3, :3] @ np.array([0.0, 0.0, 1.0])
            joint = np.eye(4, dtype=np.float64)
            joint[:3, :3] = _rot_z(float(q[joint_index]))
            transform = transform @ joint
            joint_index += 1
        body_t[name] = transform.copy()
    return body_t, origins, axes


def fk_tool0(q: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics of the ``tool0`` / ``tool_site`` frame.

    Args:
        q: Joint angles, shape ``(6,)`` or ``(N, 6)``.

    Returns:
        Position ``(3,)`` or ``(N, 3)`` and rotation ``(3, 3)`` or ``(N, 3, 3)``.
    """
    batch, squeeze = _as_batch(q)
    positions = np.zeros((batch.shape[0], 3), dtype=np.float64)
    rotations = np.zeros((batch.shape[0], 3, 3), dtype=np.float64)
    for i, qi in enumerate(batch):
        frames, _, _ = _forward_frames(qi)
        tool = frames["tool0"]
        positions[i] = tool[:3, 3]
        rotations[i] = tool[:3, :3]
    if squeeze:
        return positions[0], rotations[0]
    return positions, rotations


def body_com_fk(q: np.ndarray | torch.Tensor) -> dict[str, np.ndarray]:
    """World-frame centers of mass for every UR5e body.

    Args:
        q: Joint angles, shape ``(6,)``.

    Returns:
        Mapping of body name to COM position ``(3,)``.
    """
    batch, squeeze = _as_batch(q)
    if not squeeze and batch.shape[0] != 1:
        raise ValueError("body_com_fk expects a single configuration")
    frames, _, _ = _forward_frames(batch[0])
    coms: dict[str, np.ndarray] = {}
    for name, (_mass, local_com) in _BODY_INERTIA.items():
        transform = frames[name]
        coms[name] = transform[:3, :3] @ local_com + transform[:3, 3]
    return coms


def jacobian_tool0(q: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Geometric Jacobian of ``tool_site`` in the world frame.

    Args:
        q: Joint angles, shape ``(6,)`` or ``(N, 6)``. Torch input returns a tensor.

    Returns:
        Jacobian ``(6, 6)`` or batched ``(N, 6, 6)`` with linear rows first.
    """
    use_torch = isinstance(q, torch.Tensor)
    batch, squeeze = _as_batch(q)
    jac = np.zeros((batch.shape[0], 6, 6), dtype=np.float64)
    for i, qi in enumerate(batch):
        frames, origins, axes = _forward_frames(qi)
        point = frames["tool0"][:3, 3]
        for j in range(NUM_JOINTS):
            jac[i, :3, j] = np.cross(axes[j], point - origins[j])
            jac[i, 3:, j] = axes[j]
    if squeeze:
        out = jac[0]
    else:
        out = jac
    if use_torch:
        return torch.as_tensor(out, dtype=q.dtype, device=q.device)
    return out


def gravity_torque(q: np.ndarray | torch.Tensor) -> np.ndarray:
    """Gravity compensation torque matching MuJoCo ``mj_rne(..., flg_acc=0)``.

    Args:
        q: Joint angles, shape ``(6,)`` or ``(N, 6)``.

    Returns:
        Holding torque, shape ``(6,)`` or ``(N, 6)``.
    """
    batch, squeeze = _as_batch(q)
    tau = np.zeros((batch.shape[0], NUM_JOINTS), dtype=np.float64)
    joint_count = {
        "base": 0,
        "shoulder": 1,
        "upper_arm": 2,
        "forearm": 3,
        "wrist_1": 4,
        "wrist_2": 5,
        "wrist_3": 6,
        "tool0": 6,
    }
    for i, qi in enumerate(batch):
        frames, origins, axes = _forward_frames(qi)
        for name, (mass, local_com) in _BODY_INERTIA.items():
            transform = frames[name]
            com = transform[:3, :3] @ local_com + transform[:3, 3]
            for j in range(joint_count[name]):
                jac_v = np.cross(axes[j], com - origins[j])
                # mj_rne bias equals -J^T (m g) for a static pose.
                tau[i, j] -= float(np.dot(jac_v, mass * GRAVITY))
    if squeeze:
        return tau[0]
    return tau


def _rotation_error(rot_des: np.ndarray, rot_cur: np.ndarray) -> np.ndarray:
    """World-frame orientation error as a rotation vector.

    Uses a quaternion logarithm so the result stays finite near 180 degrees.
    """
    rot_err = np.asarray(rot_des, dtype=np.float64) @ np.asarray(rot_cur, dtype=np.float64).T
    quat = _matrix_to_quat_wxyz(rot_err)
    if quat[0] < 0.0:
        quat = -quat
    vec_norm = float(np.linalg.norm(quat[1:]))
    if vec_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vec_norm, float(quat[0]))
    return (angle / vec_norm) * quat[1:]


def _matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a unit quaternion ``(w, x, y, z)``."""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [0.25 * scale, (m[2, 1] - m[1, 2]) / scale, (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale],
            dtype=np.float64,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        quat = np.array(
            [(m[2, 1] - m[1, 2]) / scale, 0.25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale],
            dtype=np.float64,
        )
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        quat = np.array(
            [(m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale, 0.25 * scale, (m[1, 2] + m[2, 1]) / scale],
            dtype=np.float64,
        )
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        quat = np.array(
            [(m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, 0.25 * scale],
            dtype=np.float64,
        )
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return quat / norm


def dls_ik_step(
    q: np.ndarray,
    pos_des: np.ndarray,
    rot_des: np.ndarray | None = None,
    damping: float = 0.05,
    max_dq: float = 0.2,
) -> np.ndarray:
    """One damped-least-squares IK step toward a Cartesian target.

    Args:
        q: Current joints ``(6,)``.
        pos_des: Desired tool position ``(3,)``.
        rot_des: Optional desired rotation ``(3, 3)``. Position-only if omitted.
        damping: DLS damping factor.
        max_dq: Per-step joint increment clip.

    Returns:
        Updated joint vector ``(6,)``.
    """
    q = np.asarray(q, dtype=np.float64).reshape(NUM_JOINTS)
    pos_cur, rot_cur = fk_tool0(q)
    jac = np.asarray(jacobian_tool0(q), dtype=np.float64)
    pos_err = np.asarray(pos_des, dtype=np.float64).reshape(3) - pos_cur
    if rot_des is None:
        jac_use = jac[:3, :]
        err = pos_err
    else:
        jac_use = jac
        err = np.concatenate([pos_err, _rotation_error(np.asarray(rot_des), rot_cur)])
    jjt = jac_use @ jac_use.T + (damping**2) * np.eye(jac_use.shape[0])
    dq = jac_use.T @ np.linalg.solve(jjt, err)
    dq = np.clip(dq, -max_dq, max_dq)
    return q + dq


def solve_ik(
    pos_des: np.ndarray,
    q_init: np.ndarray | None = None,
    rot_des: np.ndarray | None = None,
    max_iter: int = 80,
    tol: float = 1e-4,
    damping: float = 0.05,
    max_dq: float = 0.2,
) -> tuple[np.ndarray, bool, float]:
    """Iterate DLS IK until the position error is below ``tol``.

    Returns:
        ``(q, success, position_error_m)``.
    """
    q = Q_HOME.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
    err_norm = float("inf")
    for _ in range(max_iter):
        pos_cur, rot_cur = fk_tool0(q)
        err_norm = float(np.linalg.norm(np.asarray(pos_des) - pos_cur))
        ori_ok = True
        if rot_des is not None:
            ori_ok = float(np.linalg.norm(_rotation_error(rot_des, rot_cur))) < 5e-3
        if err_norm < tol and ori_ok:
            return q, True, err_norm
        q = dls_ik_step(q, pos_des, rot_des=rot_des, damping=damping, max_dq=max_dq)
    pos_cur, rot_cur = fk_tool0(q)
    err_norm = float(np.linalg.norm(np.asarray(pos_des) - pos_cur))
    pos_ok = err_norm < max(tol * 10.0, 2e-3)
    ori_ok = True
    if rot_des is not None:
        ori_ok = float(np.linalg.norm(_rotation_error(rot_des, rot_cur))) < 2e-2
    return q, bool(pos_ok and ori_ok), err_norm


def solve_ik_batch(
    pos_des: np.ndarray,
    q_init: np.ndarray | None = None,
    rot_des: np.ndarray | None = None,
    max_iter: int = 80,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve IK independently for a batch of Cartesian targets.

    Args:
        pos_des: Target positions ``(N, 3)``.
        q_init: Optional seeds ``(N, 6)`` or a shared ``(6,)``.
        rot_des: Optional shared rotation ``(3, 3)`` or batched ``(N, 3, 3)``.

    Returns:
        Joint solutions ``(N, 6)`` and success flags ``(N,)``.
    """
    targets = np.asarray(pos_des, dtype=np.float64).reshape(-1, 3)
    n_targets = targets.shape[0]
    if q_init is None:
        seeds = np.repeat(Q_HOME.reshape(1, NUM_JOINTS), n_targets, axis=0)
    else:
        seeds_arr = np.asarray(q_init, dtype=np.float64)
        if seeds_arr.ndim == 1:
            seeds = np.repeat(seeds_arr.reshape(1, NUM_JOINTS), n_targets, axis=0)
        else:
            seeds = seeds_arr.reshape(n_targets, NUM_JOINTS)
    solutions = np.zeros((n_targets, NUM_JOINTS), dtype=np.float64)
    success = np.zeros(n_targets, dtype=bool)
    for i in range(n_targets):
        rot_i = None
        if rot_des is not None:
            rot_arr = np.asarray(rot_des, dtype=np.float64)
            rot_i = rot_arr if rot_arr.ndim == 2 else rot_arr[i]
        q_sol, ok, _err = solve_ik(
            targets[i], q_init=seeds[i], rot_des=rot_i, max_iter=max_iter, tol=tol
        )
        solutions[i] = q_sol
        success[i] = ok
    return solutions, success


def pd_gravity_torque(
    q: np.ndarray,
    qd: np.ndarray,
    q_des: np.ndarray,
    kp: np.ndarray | float,
    kd: np.ndarray | float,
    limit: float = TORQUE_LIMIT,
) -> np.ndarray:
    """Joint PD tracking with gravity compensation, clipped to motor limits.

    Args:
        q: Current joints.
        qd: Current joint velocities.
        q_des: Desired joints.
        kp: Proportional gain, scalar or ``(6,)``.
        kd: Derivative gain, scalar or ``(6,)``.
        limit: Symmetric torque clip in Nm.

    Returns:
        Commanded torques ``(6,)`` or batched ``(N, 6)``.
    """
    q_b, squeeze = _as_batch(q)
    qd_b, _ = _as_batch(qd)
    qdes_b, _ = _as_batch(q_des)
    kp_arr = np.broadcast_to(np.asarray(kp, dtype=np.float64), (NUM_JOINTS,))
    kd_arr = np.broadcast_to(np.asarray(kd, dtype=np.float64), (NUM_JOINTS,))
    tau = kp_arr * (qdes_b - q_b) - kd_arr * qd_b + gravity_torque(q_b)
    tau = np.clip(tau, -limit, limit)
    if squeeze:
        return tau[0]
    return tau


def home_rotation() -> np.ndarray:
    """Tool rotation at ``Q_HOME`` (tool Z pointing toward the table)."""
    _pos, rot = fk_tool0(Q_HOME)
    return np.asarray(rot, dtype=np.float64)
