"""UR5e + Robotiq helpers: padded qpos, Menagerie torque mapping, and MuJoCo IK."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from shared.analytical import AnalyticalModel
from shared.runtime import resolve_named_id

NUM_ARM_JOINTS = 6
DT = 0.001
Q_HOME = np.array(
    [-math.pi / 2.0, -math.pi / 2.0, math.pi / 2.0, -math.pi / 2.0, -math.pi / 2.0, 0.0],
    dtype=np.float64,
)
JOINT_LIMITS_LOWER = np.array(
    [-2.0 * math.pi, -2.0 * math.pi, -math.pi, -2.0 * math.pi, -2.0 * math.pi, -2.0 * math.pi],
    dtype=np.float64,
)
JOINT_LIMITS_UPPER = np.array(
    [2.0 * math.pi, 2.0 * math.pi, math.pi, 2.0 * math.pi, 2.0 * math.pi, 2.0 * math.pi],
    dtype=np.float64,
)
VELOCITY_LIMITS = np.array([3.14, 3.14, 3.14, 6.28, 6.28, 6.28], dtype=np.float64)
TORQUE_LIMITS = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0], dtype=np.float64)
ACC_LIMITS = np.array([8.0, 8.0, 8.0, 16.0, 16.0, 16.0], dtype=np.float64)
EE_SITE_NAME = "2f85_pinch"
ATTACHMENT_SITE_NAME = "attachment_site"
GRIPPER_ACTUATOR_NAME = "2f85_fingers_actuator"
GRIPPER_OPEN_CTRL = 0.0
GRIPPER_TIP_OFFSET = 0.1558
TABLE_SURFACE_Z = 0.315
DEFAULT_APPROACH_HEIGHT = TABLE_SURFACE_Z + GRIPPER_TIP_OFFSET + 0.12


def pad_arm_qpos(mj_model: mujoco.MjModel, q_arm: np.ndarray) -> np.ndarray:
    """Write the 6 arm joints into a full model ``qpos``, leaving the gripper open."""
    qpos = np.asarray(mj_model.qpos0, dtype=np.float64).copy()
    arm = np.asarray(q_arm, dtype=np.float64).reshape(-1)
    if arm.size == int(mj_model.nq):
        return arm.copy()
    if arm.size != NUM_ARM_JOINTS:
        raise ValueError(f"Expected 6 arm joints or nq={mj_model.nq}, got {arm.size}")
    qpos[:NUM_ARM_JOINTS] = arm
    return qpos


def arm_qpos(qpos: np.ndarray) -> np.ndarray:
    """Return the first 6 arm joints from a full or arm-only configuration."""
    return np.asarray(qpos, dtype=np.float64).reshape(-1)[:NUM_ARM_JOINTS].copy()


def arm_qvel(qvel: np.ndarray) -> np.ndarray:
    """Return the first 6 arm velocities."""
    return np.asarray(qvel, dtype=np.float64).reshape(-1)[:NUM_ARM_JOINTS].copy()


def clip_torques(tau: np.ndarray) -> np.ndarray:
    """Clip arm torques to the UR5e limits."""
    return np.clip(np.asarray(tau, dtype=np.float64).reshape(NUM_ARM_JOINTS), -TORQUE_LIMITS, TORQUE_LIMITS)


def gravity_torque(analytical: AnalyticalModel, q_arm: np.ndarray) -> np.ndarray:
    """Return arm gravity ``g(q)`` from MuJoCo bias forces at zero velocity."""
    q_full = pad_arm_qpos(analytical.model, q_arm)
    bias = analytical.bias_forces(q_full, np.zeros(analytical.model.nv, dtype=np.float64))
    return np.asarray(bias[:NUM_ARM_JOINTS], dtype=np.float64).copy()


def site_pose(analytical: AnalyticalModel, q_arm: np.ndarray, site_name: str = EE_SITE_NAME) -> tuple[np.ndarray, np.ndarray]:
    """Return pinch-site position and rotation for an arm configuration."""
    return analytical.fk_site(pad_arm_qpos(analytical.model, q_arm), site_name)


def site_jacobian_arm(analytical: AnalyticalModel, q_arm: np.ndarray, site_name: str = EE_SITE_NAME) -> np.ndarray:
    """Return the 6x6 arm block of the pinch-site Jacobian."""
    jac = analytical.site_jacobian(pad_arm_qpos(analytical.model, q_arm), site_name)
    return jac[:, :NUM_ARM_JOINTS]


def topdown_rotation(analytical: AnalyticalModel) -> np.ndarray:
    """Return the pinch-site orientation at ``Q_HOME``."""
    _pos, rot = site_pose(analytical, Q_HOME)
    return rot.copy()


def _rotation_error(rot_des: np.ndarray, rot_cur: np.ndarray) -> np.ndarray:
    """World-frame orientation error as a rotation vector."""
    rot_err = np.asarray(rot_des) @ np.asarray(rot_cur).T
    skew = np.array(
        [rot_err[2, 1] - rot_err[1, 2], rot_err[0, 2] - rot_err[2, 0], rot_err[1, 0] - rot_err[0, 1]],
        dtype=np.float64,
    )
    return 0.5 * skew


def solve_dls_ik(
    analytical: AnalyticalModel,
    x_target: np.ndarray,
    rot_target: np.ndarray,
    q_init: np.ndarray,
    max_iter: int = 300,
    tol: float = 1.0e-4,
    alpha: float = 0.5,
    lambda_sq: float = 1.0e-4,
) -> np.ndarray | None:
    """Solve full 6D IK on ``2f85_pinch`` with damped least squares."""
    q = arm_qpos(q_init)
    target = np.asarray(x_target, dtype=np.float64).reshape(3)
    rot_des = np.asarray(rot_target, dtype=np.float64).reshape(3, 3)
    for _ in range(int(max_iter)):
        pos, rot = site_pose(analytical, q)
        pos_err = target - pos
        ori_err = _rotation_error(rot_des, rot)
        err = np.concatenate([pos_err, ori_err])
        if float(np.linalg.norm(err)) < tol:
            return q
        jac = site_jacobian_arm(analytical, q)
        jjt = jac @ jac.T + float(lambda_sq) * np.eye(6)
        dq = float(alpha) * jac.T @ np.linalg.solve(jjt, err)
        q = np.clip(q + dq, JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
    return None


def solve_ik_xy(
    analytical: AnalyticalModel,
    xy: np.ndarray,
    z: float,
    q_init: np.ndarray,
    max_iter: int = 50,
) -> np.ndarray:
    """Position-only IK for the pinch site at ``(xy[0], xy[1], z)``."""
    target = np.array([float(xy[0]), float(xy[1]), float(z)], dtype=np.float64)
    q = arm_qpos(q_init)
    for _ in range(int(max_iter)):
        pos, _rot = site_pose(analytical, q)
        err = target - pos
        if float(np.linalg.norm(err)) < 1.0e-4:
            break
        jac = site_jacobian_arm(analytical, q)[:3, :]
        dq = np.linalg.lstsq(jac, err, rcond=None)[0]
        q = np.clip(q + dq * 0.5, JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
    return q


def compute_above_table_config(
    analytical: AnalyticalModel,
    xy_des: np.ndarray,
    z_height: float = DEFAULT_APPROACH_HEIGHT,
    q_seed: np.ndarray | None = None,
) -> np.ndarray:
    """Solve a top-down IK configuration above the table target."""
    seed = Q_HOME.copy() if q_seed is None else arm_qpos(q_seed)
    rot_down = topdown_rotation(analytical)
    target = np.array([float(xy_des[0]), float(xy_des[1]), float(z_height)], dtype=np.float64)
    q_sol = solve_dls_ik(analytical, target, rot_down, seed)
    if q_sol is None:
        raise RuntimeError(f"Failed to solve above-table IK for target {target.tolist()}")
    return q_sol


def arm_torques_to_ctrl(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    tau: np.ndarray,
    gripper_ctrl: float = GRIPPER_OPEN_CTRL,
    actuator_length: np.ndarray | None = None,
    actuator_velocity: np.ndarray | None = None,
) -> np.ndarray:
    """Map desired arm torques onto Menagerie position-servo controls.

    Matches Lab 3: invert the affine servo with the live
    ``mj_data.actuator_length`` / ``actuator_velocity`` values. After
    ``mj_step`` those fields still hold the previous transmission state, which
    is the same sample the original controller used. CUDA callers may pass the
    Warp ``actuator_length`` / ``actuator_velocity`` vectors directly.
    """
    tau_arr = np.asarray(tau, dtype=np.float64).reshape(NUM_ARM_JOINTS)
    ctrl = np.zeros(int(mj_model.nu), dtype=np.float64)
    length_src = mj_data.actuator_length if actuator_length is None else actuator_length
    velocity_src = mj_data.actuator_velocity if actuator_velocity is None else actuator_velocity
    length_arr = np.asarray(length_src, dtype=np.float64).reshape(-1)
    velocity_arr = np.asarray(velocity_src, dtype=np.float64).reshape(-1)
    if length_arr.size < NUM_ARM_JOINTS or velocity_arr.size < NUM_ARM_JOINTS:
        raise RuntimeError(
            "actuator_length/actuator_velocity are shorter than the 6 arm servos: "
            f"{length_arr.size}/{velocity_arr.size}"
        )
    for act_id in range(NUM_ARM_JOINTS):
        gain = float(mj_model.actuator_gainprm[act_id, 0])
        bias0 = float(mj_model.actuator_biasprm[act_id, 0])
        bias1 = float(mj_model.actuator_biasprm[act_id, 1])
        bias2 = float(mj_model.actuator_biasprm[act_id, 2])
        length = float(length_arr[act_id])
        velocity = float(velocity_arr[act_id])
        ctrl_i = (tau_arr[act_id] - (bias0 + bias1 * length + bias2 * velocity)) / gain
        if mj_model.actuator_ctrllimited[act_id]:
            lo, hi = mj_model.actuator_ctrlrange[act_id]
            ctrl_i = float(np.clip(ctrl_i, lo, hi))
        ctrl[act_id] = ctrl_i
    grip_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR_NAME))
    if grip_id >= 0:
        ctrl[grip_id] = float(gripper_ctrl)
    elif mj_model.nu > NUM_ARM_JOINTS:
        ctrl[NUM_ARM_JOINTS] = float(gripper_ctrl)
    return ctrl


def _is_ee_contact_body(name: str | None) -> bool:
    """Return True for wrist_3_link or a Robotiq body, including Newton labels."""
    if not name:
        return False
    text = str(name)
    leaf = text.split("/")[-1]
    if text == "wrist_3_link" or leaf == "wrist_3_link" or "wrist_3_link" in text:
        return True
    return text.startswith("2f85_") or leaf.startswith("2f85_") or "2f85_" in text


def ee_body_ids(mj_model: mujoco.MjModel) -> list[int]:
    """Return wrist_3_link and every mounted Robotiq body id.

    Bundle models use short names such as ``wrist_3_link``. Newton solver
    models prefix those labels, so matching uses the leaf and the ``2f85_``
    token rather than an exact bundle name.
    """
    ids: list[int] = []
    for body_id in range(int(mj_model.nbody)):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if _is_ee_contact_body(name):
            ids.append(int(body_id))
    if not ids:
        raise RuntimeError("No EE contact bodies found on the UR5e + Robotiq model")
    return ids


def table_geom_id(mj_model: mujoco.MjModel) -> int:
    """Return the table-top geom id, including a unique Newton suffix."""
    return resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")


def pinch_site_id(mj_model: mujoco.MjModel) -> int:
    """Return the Robotiq pinch site id."""
    return resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)


def read_contact_force_z(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    ee_ids: list[int],
    table_gid: int,
    contact_geoms: list[tuple[int, int]] | None = None,
) -> float:
    """Sum EE-table contact force in Z. Positive means pressing into the table.

    Matches Lab 3: every EE-table contact contributes, including the first
    pad contact. ``contact_geoms`` replaces possibly corrupted host geom ids
    on the Warp path.
    """
    total_fz = 0.0
    ncon = int(mj_data.ncon)
    ngeom = int(mj_model.ngeom)
    nbody = int(mj_model.nbody)
    table_gid = int(table_gid)
    if table_gid < 0 or table_gid >= ngeom:
        raise RuntimeError(
            f"table_gid {table_gid} is outside mj_model.ngeom {ngeom}; "
            "contact ids must come from the same solver model as mj_data.contact"
        )
    if contact_geoms is not None and len(contact_geoms) != ncon:
        raise RuntimeError(f"contact_geoms length {len(contact_geoms)} != ncon {ncon}")
    ee_set = set(int(v) for v in ee_ids)
    if any(body_id < 0 or body_id >= nbody for body_id in ee_set):
        raise RuntimeError(f"ee_ids {sorted(ee_set)} are outside mj_model.nbody {nbody}")
    for i in range(ncon):
        contact = mj_data.contact[i]
        if contact_geoms is None:
            g1, g2 = int(contact.geom1), int(contact.geom2)
        else:
            g1, g2 = int(contact_geoms[i][0]), int(contact_geoms[i][1])
        if g1 < 0 or g2 < 0 or g1 >= ngeom or g2 >= ngeom:
            raise RuntimeError(
                f"contact geom ids ({g1}, {g2}) are outside mj_model.ngeom {ngeom}; "
                "Warp host geom1/geom2 can be corrupted, so CUDA reads must pass "
                "contact_geoms from mjw_data.contact.geom in the solver id space"
            )
        body1 = int(mj_model.geom_bodyid[g1])
        body2 = int(mj_model.geom_bodyid[g2])
        if body1 < 0 or body2 < 0 or body1 >= nbody or body2 >= nbody:
            raise RuntimeError(
                f"geom_bodyid ({body1}, {body2}) is outside mj_model.nbody {nbody}"
            )
        is_ee_table = False
        if g1 == table_gid and body2 in ee_set:
            is_ee_table = True
        elif g2 == table_gid and body1 in ee_set:
            is_ee_table = True
        if not is_ee_table:
            continue
        wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(mj_model, mj_data, i, wrench)
        normal = np.asarray(contact.frame[:3], dtype=np.float64)
        fz = float(wrench[0]) * float(normal[2])
        if g2 == table_gid:
            fz = -fz
        total_fz += fz
    return abs(total_fz)


def newton_collider_classes(bundle_collider: tuple[str, ...]) -> tuple[str, ...]:
    """Return exact collider class names. Never a regex such as ``.*collision.*``."""
    if bundle_collider:
        return tuple(bundle_collider)
    return ("collision",)


def add_bundle_mjcf(builder: Any, bundle: Any) -> None:
    """Load a cached scene into Newton from a file path, never XML text."""
    builder.add_mjcf(
        str(bundle.xml_path),
        parse_meshes=True,
        parse_visuals=True,
        visual_classes=bundle.visual_classes or ("visual",),
        collider_classes=newton_collider_classes(bundle.collider_classes),
        force_show_colliders=False,
        ctrl_direct=True,
        enable_self_collisions=True,
    )
