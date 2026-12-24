"""Lab 6 dual-arm helpers: FK / IK, joint PD, grasp poses, and the bimanual state machine.

The source lab used Pinocchio and torque motors. This port uses MuJoCo
analytical FK / Jacobian / gravity and Menagerie position-servo inversion.
Both bases keep the Menagerie orientation. Cooperative carry uses weld
constraints, matching ``lab-6-dual-arm`` at ``bccdbd14``.
"""

from __future__ import annotations

import enum
import math
import re
from typing import Any

import mujoco
import numpy as np

from shared.analytical import AnalyticalModel
from shared.grasp import rotation_log
from shared.lab34_runtime import live_ncon, sim_mj_model_data
from shared.robotiq import DT, TORQUE_LIMITS
from shared.runtime import CpuMuJoCoSim
from shared.scenes import (
    LAB6_BOX_HALF,
    LAB6_BOX_INIT_POS,
    LAB6_LEFT_BASE,
    LAB6_RIGHT_BASE,
    LAB6_TABLE_SURFACE_Z,
    SceneBundle,
)

NUM_JOINTS_PER_ARM = 6
NUM_JOINTS_TOTAL = 12
LEFT_JOINT_SLICE = slice(0, 6)
RIGHT_JOINT_SLICE = slice(6, 12)
LEFT_CTRL_SLICE = slice(0, 6)
RIGHT_CTRL_SLICE = slice(6, 12)
Q_HOME_LEFT = np.array(
    [-math.pi / 2.0, -math.pi / 2.0, math.pi / 2.0, -math.pi / 2.0, -math.pi / 2.0, 0.0],
    dtype=np.float64,
)
Q_HOME_RIGHT = Q_HOME_LEFT.copy()
GRASP_STANDOFF = 0.05
APPROACH_STANDOFF = 0.10
CONTACT_PENETRATION = 0.02
LIFT_DZ = 0.15
CARRY_DY = 0.20
PLACE_Z = LAB6_TABLE_SURFACE_Z + float(LAB6_BOX_HALF[2])
BOX_QPOS_ADR = 12
M1_KP = 100.0
M1_KD = 10.0
M3_KP = 500.0
M3_KD = 50.0
M4_KP = 300.0
M4_KD = 40.0
M1_ERR_GATE = 0.001
M1_VEL_GATE = 0.01
M2_FK_GATE_MM = 1.0
M2_IK_GATE_MM = 0.5
M3_EE_GATE_MM = 5.0
M3_ARRIVAL_GATE_MS = 50.0
M3_ZDOT_GATE = 0.9
M4_LIFT_GATE_M = 0.13
M4_CARRY_GATE_M = 0.18
M4_PLACE_GATE_M = 0.03
M4_ROT_GATE_DEG = 10.0

M1_TARGETS = (
    (
        "T1: shoulder lift + elbow",
        np.array([-1.7, -1.2, 1.0, -0.8, -1.0, 0.3], dtype=np.float64),
        np.array([-1.4, -1.0, 0.8, -1.2, -1.8, -0.3], dtype=np.float64),
    ),
    (
        "T2: wrist-dominant motion",
        np.array([-1.5, -1.0, 0.8, -1.5, -1.8, 0.5], dtype=np.float64),
        np.array([-1.7, -1.8, 1.8, -0.5, -1.2, 0.8], dtype=np.float64),
    ),
    (
        "T3: return near home",
        np.array([-1.6, -1.6, 1.5, -1.4, -1.4, 0.1], dtype=np.float64),
        np.array([-1.5, -1.5, 1.6, -1.6, -1.6, -0.1], dtype=np.float64),
    ),
)

M2_FK_CONFIGS = (
    ("Home", Q_HOME_LEFT.copy(), Q_HOME_RIGHT.copy()),
    (
        "Shoulder lift varied",
        np.array([-1.7, -1.2, 1.0, -0.8, -1.0, 0.3], dtype=np.float64),
        np.array([-1.4, -1.0, 0.8, -1.2, -1.8, -0.3], dtype=np.float64),
    ),
    (
        "Wrist dominant",
        np.array([-1.5, -1.0, 0.8, -1.5, -1.8, 0.5], dtype=np.float64),
        np.array([-1.7, -1.8, 1.8, -0.5, -1.2, 0.8], dtype=np.float64),
    ),
    (
        "Near home",
        np.array([-1.6, -1.6, 1.5, -1.4, -1.4, 0.1], dtype=np.float64),
        np.array([-1.5, -1.5, 1.6, -1.6, -1.6, -0.1], dtype=np.float64),
    ),
    (
        "Elbow up",
        np.array([-math.pi / 2.0, -0.5, 0.5, -1.0, -1.0, 0.0], dtype=np.float64),
        np.array([-math.pi / 2.0, -2.0, 2.0, -1.5, -2.0, 0.0], dtype=np.float64),
    ),
)


def lab6_home_qpos(bundle: SceneBundle) -> np.ndarray:
    """Return Lab 6 home ``qpos`` with the box at its table pose."""
    qpos = np.asarray(bundle.mj_model.qpos0, dtype=np.float64).copy()
    qpos[LEFT_JOINT_SLICE] = Q_HOME_LEFT
    qpos[RIGHT_JOINT_SLICE] = Q_HOME_RIGHT
    qpos[BOX_QPOS_ADR : BOX_QPOS_ADR + 3] = LAB6_BOX_INIT_POS
    qpos[BOX_QPOS_ADR + 3 : BOX_QPOS_ADR + 7] = (1.0, 0.0, 0.0, 0.0)
    return qpos


def wrap_joints(q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Wrap each joint to the equivalent angle closest to ``q_ref``."""
    q_out = np.asarray(q, dtype=np.float64).copy()
    ref = np.asarray(q_ref, dtype=np.float64)
    for index in range(q_out.size):
        diff = q_out[index] - ref[index]
        q_out[index] = ref[index] + ((diff + math.pi) % (2.0 * math.pi) - math.pi)
    return q_out


def rotation_facing(direction: np.ndarray) -> np.ndarray:
    """Build a rotation whose Z axis follows ``direction`` and Y is near world up."""
    z_axis = np.asarray(direction, dtype=np.float64).reshape(3)
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1.0e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1.0e-12)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def site_name_for_arm(arm: str) -> str:
    """Return the EE site name for ``left`` or ``right``."""
    if arm not in {"left", "right"}:
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    return f"{arm}_ee_site"


def joint_slice_for_arm(arm: str) -> slice:
    """Return the qpos slice for one arm."""
    return LEFT_JOINT_SLICE if arm == "left" else RIGHT_JOINT_SLICE


def pad_dual_qpos(mj_model: mujoco.MjModel, q_left: np.ndarray, q_right: np.ndarray) -> np.ndarray:
    """Write both arm configurations into a full Lab 6 ``qpos``."""
    qpos = np.asarray(mj_model.qpos0, dtype=np.float64).copy()
    qpos[LEFT_JOINT_SLICE] = np.asarray(q_left, dtype=np.float64).reshape(6)
    qpos[RIGHT_JOINT_SLICE] = np.asarray(q_right, dtype=np.float64).reshape(6)
    qpos[BOX_QPOS_ADR : BOX_QPOS_ADR + 3] = LAB6_BOX_INIT_POS
    qpos[BOX_QPOS_ADR + 3 : BOX_QPOS_ADR + 7] = (1.0, 0.0, 0.0, 0.0)
    return qpos


class DualArmModel:
    """MuJoCo analytical FK, Jacobian, and DLS IK for both UR5e arms."""

    def __init__(self, analytical: AnalyticalModel) -> None:
        self.analytical = analytical
        self.model = analytical.model

    def fk(self, arm: str, q_left: np.ndarray, q_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return EE position and rotation for one arm."""
        qpos = pad_dual_qpos(self.model, q_left, q_right)
        return self.analytical.fk_site(qpos, site_name_for_arm(arm))

    def jacobian(self, arm: str, q_left: np.ndarray, q_right: np.ndarray) -> np.ndarray:
        """Return the 6x6 arm block of the EE-site Jacobian."""
        qpos = pad_dual_qpos(self.model, q_left, q_right)
        jac = self.analytical.site_jacobian(qpos, site_name_for_arm(arm))
        return jac[:, joint_slice_for_arm(arm)]

    def ik_single(
        self,
        arm: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        q_init: np.ndarray,
        q_other: np.ndarray,
        damping: float = 0.01,
        max_iter: int = 200,
        tol_pos: float = 1.0e-4,
        tol_rot: float = 1.0e-3,
        dq_max: float = 0.5,
    ) -> tuple[np.ndarray, bool, dict[str, float]]:
        """Single-start DLS IK for one arm."""
        q = np.asarray(q_init, dtype=np.float64).reshape(6).copy()
        other = np.asarray(q_other, dtype=np.float64).reshape(6)
        target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        pos_only = target_rot is None
        rot_des = None if pos_only else np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
        for iteration in range(int(max_iter)):
            q_left = q if arm == "left" else other
            q_right = other if arm == "left" else q
            pos, rot = self.fk(arm, q_left, q_right)
            pos_err = target - pos
            if pos_only:
                err = pos_err
                if float(np.linalg.norm(err)) < tol_pos:
                    return q, True, {"iter": float(iteration + 1), "pos_err": float(np.linalg.norm(err))}
                jac = self.jacobian(arm, q_left, q_right)[:3, :]
            else:
                rot_err = rotation_log(rot_des @ rot.T)
                err = np.concatenate([pos_err, rot_err])
                if float(np.linalg.norm(pos_err)) < tol_pos and float(np.linalg.norm(rot_err)) < tol_rot:
                    return q, True, {
                        "iter": float(iteration + 1),
                        "pos_err": float(np.linalg.norm(pos_err)),
                        "rot_err": float(np.linalg.norm(rot_err)),
                    }
                jac = self.jacobian(arm, q_left, q_right)
            jjt = jac @ jac.T
            dq = jac.T @ np.linalg.solve(jjt + float(damping) ** 2 * np.eye(jjt.shape[0]), err)
            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > dq_max:
                dq = dq * (dq_max / dq_norm)
            q = q + dq
        q_left = q if arm == "left" else other
        q_right = other if arm == "left" else q
        pos, rot = self.fk(arm, q_left, q_right)
        info: dict[str, float] = {"iter": float(max_iter), "pos_err": float(np.linalg.norm(target - pos))}
        if not pos_only:
            info["rot_err"] = float(np.linalg.norm(rotation_log(rot_des @ rot.T)))
        return q, False, info

    def ik(
        self,
        arm: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        q_other: np.ndarray | None = None,
        n_restarts: int = 8,
        seed: int = 42,
    ) -> tuple[np.ndarray, bool, dict[str, float]]:
        """Multi-start DLS IK for one arm."""
        q0 = Q_HOME_LEFT if arm == "left" else Q_HOME_RIGHT
        other = Q_HOME_RIGHT if arm == "left" else Q_HOME_LEFT
        if q_other is not None:
            other = np.asarray(q_other, dtype=np.float64).reshape(6)
        q_start = q0.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(6)
        q_sol, converged, info = self.ik_single(arm, target_pos, target_rot, q_start, other)
        if converged:
            return q_sol, True, info
        best_q, best_info = q_sol, info
        best_err = float(info["pos_err"])
        rng = np.random.default_rng(seed)
        for _ in range(int(n_restarts)):
            q_rand = q0 + rng.uniform(-1.0, 1.0, size=NUM_JOINTS_PER_ARM)
            q_sol, converged, info = self.ik_single(arm, target_pos, target_rot, q_rand, other)
            if converged:
                return q_sol, True, info
            if float(info["pos_err"]) < best_err:
                best_q, best_info, best_err = q_sol, info, float(info["pos_err"])
        return best_q, False, best_info


def dual_arm_torques_to_ctrl(
    mj_model: mujoco.MjModel,
    tau_left: np.ndarray,
    tau_right: np.ndarray,
    actuator_length: np.ndarray,
    actuator_velocity: np.ndarray,
) -> np.ndarray:
    """Invert all 12 Menagerie position servos from live actuator state."""
    tau = np.concatenate(
        [
            np.clip(np.asarray(tau_left, dtype=np.float64).reshape(6), -TORQUE_LIMITS, TORQUE_LIMITS),
            np.clip(np.asarray(tau_right, dtype=np.float64).reshape(6), -TORQUE_LIMITS, TORQUE_LIMITS),
        ]
    )
    ctrl = np.zeros(int(mj_model.nu), dtype=np.float64)
    length_arr = np.asarray(actuator_length, dtype=np.float64).reshape(-1)
    velocity_arr = np.asarray(actuator_velocity, dtype=np.float64).reshape(-1)
    if length_arr.size < NUM_JOINTS_TOTAL or velocity_arr.size < NUM_JOINTS_TOTAL:
        raise RuntimeError(
            "actuator_length/actuator_velocity are shorter than the 12 dual-arm servos: "
            f"{length_arr.size}/{velocity_arr.size}"
        )
    for act_id in range(NUM_JOINTS_TOTAL):
        gain = float(mj_model.actuator_gainprm[act_id, 0])
        bias0 = float(mj_model.actuator_biasprm[act_id, 0])
        bias1 = float(mj_model.actuator_biasprm[act_id, 1])
        bias2 = float(mj_model.actuator_biasprm[act_id, 2])
        ctrl_i = (tau[act_id] - (bias0 + bias1 * float(length_arr[act_id]) + bias2 * float(velocity_arr[act_id]))) / gain
        if mj_model.actuator_ctrllimited[act_id]:
            lo, hi = mj_model.actuator_ctrlrange[act_id]
            ctrl_i = float(np.clip(ctrl_i, lo, hi))
        ctrl[act_id] = ctrl_i
    return ctrl


def live_actuator_state(sim: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return live actuator length and velocity, using Warp device reads on CUDA."""
    if hasattr(sim, "device_actuator_length") and getattr(sim, "solver_mode", "") == "mujoco_warp":
        return sim.device_actuator_length(), sim.device_actuator_velocity()
    mj_model, mj_data, _geoms = sim_mj_model_data(sim)
    del mj_model
    return (
        np.asarray(mj_data.actuator_length, dtype=np.float64).copy(),
        np.asarray(mj_data.actuator_velocity, dtype=np.float64).copy(),
    )


class DualArmJointPD:
    """Joint PD + gravity compensation for both arms."""

    def __init__(self, analytical: AnalyticalModel, kp: float = M1_KP, kd: float = M1_KD) -> None:
        self.analytical = analytical
        self.kp = float(kp)
        self.kd = float(kd)
        self.saturated = False

    def compute(self, qpos: np.ndarray, qvel: np.ndarray, q_left: np.ndarray, q_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return clipped PD + gravity torques for both arms."""
        q = np.asarray(qpos, dtype=np.float64).reshape(-1)
        qd = np.asarray(qvel, dtype=np.float64).reshape(-1)
        bias = self.analytical.bias_forces(q, qd)
        tau_left = self.kp * (np.asarray(q_left) - q[LEFT_JOINT_SLICE]) + self.kd * (0.0 - qd[LEFT_JOINT_SLICE]) + bias[LEFT_JOINT_SLICE]
        tau_right = self.kp * (np.asarray(q_right) - q[RIGHT_JOINT_SLICE]) + self.kd * (0.0 - qd[RIGHT_JOINT_SLICE]) + bias[RIGHT_JOINT_SLICE]
        clipped_left = np.clip(tau_left, -TORQUE_LIMITS, TORQUE_LIMITS)
        clipped_right = np.clip(tau_right, -TORQUE_LIMITS, TORQUE_LIMITS)
        self.saturated = not (np.allclose(tau_left, clipped_left) and np.allclose(tau_right, clipped_right))
        return clipped_left, clipped_right


def compute_ee_targets_from_box(
    box_pos: np.ndarray,
    box_rot: np.ndarray,
    standoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return left/right EE targets from the current box pose."""
    box_x = np.asarray(box_rot, dtype=np.float64).reshape(3, 3)[:, 0]
    half_x = float(LAB6_BOX_HALF[0])
    left_pos = np.asarray(box_pos, dtype=np.float64) - box_x * (half_x + float(standoff))
    right_pos = np.asarray(box_pos, dtype=np.float64) + box_x * (half_x + float(standoff))
    return left_pos, rotation_facing(box_x), right_pos, rotation_facing(-box_x)


def box_pose_from_qpos(qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return box XYZ and a rotation matrix from the free-joint qpos."""
    q = np.asarray(qpos, dtype=np.float64).reshape(-1)
    pos = q[BOX_QPOS_ADR : BOX_QPOS_ADR + 3].copy()
    quat = q[BOX_QPOS_ADR + 3 : BOX_QPOS_ADR + 7]
    rot = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, quat)
    return pos, rot.reshape(3, 3)


def arm_collision_count(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, arm: str) -> int:
    """Count penetrating contacts that involve one arm, ignoring box-table pairs."""
    bad = 0
    for contact_id in range(int(mj_data.ncon)):
        contact = mj_data.contact[contact_id]
        if np.isnan(contact.dist) or float(contact.dist) > -0.001:
            continue
        body1 = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.geom_bodyid[int(contact.geom1)])) or ""
        body2 = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.geom_bodyid[int(contact.geom2)])) or ""
        leaf1 = body1.split("/")[-1]
        leaf2 = body2.split("/")[-1]
        joined = f"{leaf1} {leaf2}"
        if ("table" in joined and "box" in joined):
            continue
        if arm in leaf1 or arm in leaf2 or f"{arm}_" in body1 or f"{arm}_" in body2:
            bad += 1
    return bad


def find_collision_free_ik(
    dual: DualArmModel,
    arm: str,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    q_ref: np.ndarray,
    mj_model: mujoco.MjModel,
    q_other: np.ndarray,
    q_init: np.ndarray | None = None,
    n_trials: int = 300,
    seed: int = 42,
) -> tuple[np.ndarray | None, bool]:
    """Search for a collision-free IK solution closest to ``q_init``."""
    rng = np.random.default_rng(seed)
    center = q_ref if q_init is None else np.asarray(q_init, dtype=np.float64)
    best_q: np.ndarray | None = None
    best_dist = float("inf")
    data = mujoco.MjData(mj_model)
    jslice = joint_slice_for_arm(arm)
    for trial in range(int(n_trials)):
        qi = center.copy() if trial == 0 else center + rng.uniform(-2.5, 2.5, size=NUM_JOINTS_PER_ARM)
        q_sol, ok, _info = dual.ik_single(arm, target_pos, target_rot, qi, q_other)
        if not ok:
            continue
        q_wrapped = wrap_joints(q_sol, q_ref)
        q_left = q_wrapped if arm == "left" else q_other
        q_right = q_other if arm == "left" else q_wrapped
        pos, _rot = dual.fk(arm, q_left, q_right)
        if float(np.linalg.norm(pos - target_pos)) > 0.001:
            continue
        data.qpos[:] = pad_dual_qpos(mj_model, q_left, q_right)
        mujoco.mj_forward(mj_model, data)
        if arm_collision_count(mj_model, data, arm) > 0:
            continue
        dist = float(np.linalg.norm(q_wrapped - center))
        if dist < best_dist:
            best_dist = dist
            best_q = q_wrapped.copy()
    return best_q, best_q is not None


class State(enum.Enum):
    """Bimanual carry states."""

    APPROACH = 1
    CLOSE = 2
    GRASP = 3
    LIFT = 4
    CARRY = 5
    PLACE = 6
    DONE = 7


def _solver_models(sim: Any) -> tuple[Any, Any]:
    """Return the model/data that own equality constraints for this backend."""
    if isinstance(sim, CpuMuJoCoSim):
        return sim.model, sim.data
    mj_model = getattr(getattr(sim, "solver", None), "mj_model", None)
    mj_data = getattr(getattr(sim, "solver", None), "mj_data", None)
    if mj_model is None or mj_data is None:
        raise RuntimeError("Newton solver does not expose mj_model/mj_data for weld updates")
    return mj_model, mj_data


def set_weld_relpose(sim: Any, weld_name: str, body1_name: str, body2_name: str) -> None:
    """Write the current relative pose into a weld before activation.

    Body ids are resolved on the solver model. Newton prefixes labels, so the
    lookup matches the leaf token as well as the short bundle name.
    """
    mj_model, mj_data = _solver_models(sim)
    if not isinstance(sim, CpuMuJoCoSim):
        mj_model, mj_data, _geoms = sim_mj_model_data(sim)
    weld_id = _resolve_eq_id(mj_model, weld_name)
    body1 = _resolve_body_id(mj_model, body1_name)
    body2 = _resolve_body_id(mj_model, body2_name)
    pos1 = np.asarray(mj_data.xpos[body1], dtype=np.float64)
    mat1 = np.asarray(mj_data.xmat[body1], dtype=np.float64).reshape(3, 3)
    pos2 = np.asarray(mj_data.xpos[body2], dtype=np.float64)
    mat2 = np.asarray(mj_data.xmat[body2], dtype=np.float64).reshape(3, 3)
    rel_pos = mat1.T @ (pos2 - pos1)
    rel_mat = mat1.T @ mat2
    rel_quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(rel_quat, rel_mat.reshape(-1))
    eq_data = mj_model.eq_data[weld_id]
    eq_data[0:3] = 0.0
    eq_data[3:6] = rel_pos
    eq_data[6:10] = rel_quat
    eq_data[10] = 1.0
    bundle_model = getattr(getattr(sim, "bundle", None), "mj_model", None)
    if bundle_model is not None and bundle_model is not mj_model:
        bundle_id = int(mujoco.mj_name2id(bundle_model, mujoco.mjtObj.mjOBJ_EQUALITY, weld_name))
        if bundle_id >= 0:
            bundle_model.eq_data[bundle_id][:] = eq_data
    _sync_weld_eq_data_to_warp(sim, weld_id, np.asarray(eq_data, dtype=np.float64))


def set_weld_active(sim: Any, weld_name: str, active: bool) -> None:
    """Activate or release a named weld on the live solver data."""
    mj_model, mj_data = _solver_models(sim)
    if not isinstance(sim, CpuMuJoCoSim):
        mj_model, mj_data, _geoms = sim_mj_model_data(sim)
    weld_id = _resolve_eq_id(mj_model, weld_name)
    mj_data.eq_active[weld_id] = 1 if active else 0
    _sync_weld_eq_active_to_warp(sim, weld_id, bool(active))


def _warp_equality_arrays(sim: Any) -> tuple[Any, Any] | None:
    """Return live Warp ``eq_data`` and ``eq_active`` arrays when the backend has them."""
    if isinstance(sim, CpuMuJoCoSim):
        return None
    solver = getattr(sim, "solver", None)
    mjw_model = getattr(solver, "mjw_model", None)
    mjw_data = getattr(solver, "mjw_data", None)
    if mjw_model is None or mjw_data is None:
        return None
    eq_data = getattr(mjw_model, "eq_data", None)
    eq_active = getattr(mjw_data, "eq_active", None)
    if eq_data is None or eq_active is None:
        return None
    return eq_data, eq_active


def _assign_warp_array(sim: Any, array: Any, host: np.ndarray) -> None:
    """Write ``host`` into an existing Warp array without replacing the buffer.

    CUDA graphs keep the device pointer captured at graph build time. ``assign``
    updates that same allocation in place. MuJoCo Warp constraint kernels take
    ``eq_data`` and ``eq_active`` as array arguments and read them on every
    launch, so an in-place weld toggle does not need a graph recapture. If the
    device pointer changes, the runtime marks the captured graph stale.
    """
    before_ptr = getattr(array, "ptr", None)
    before_id = id(array)
    current = np.asarray(array.numpy())
    typed = np.ascontiguousarray(host, dtype=current.dtype)
    array.assign(typed)
    after_ptr = getattr(array, "ptr", None)
    if id(array) != before_id or (before_ptr is not None and after_ptr != before_ptr):
        setattr(sim, "_cuda_graph_stale", True)


def _write_eq_data_row(host: np.ndarray, weld_id: int, row: np.ndarray) -> np.ndarray:
    """Copy one weld row into a Warp ``eq_data`` host snapshot."""
    out = np.array(host, copy=True)
    values = np.asarray(row, dtype=np.float64).reshape(-1)
    if out.ndim == 3:
        if weld_id < 0 or weld_id >= int(out.shape[1]):
            raise RuntimeError(f"Warp eq_data weld id {weld_id} is outside shape {out.shape}")
        width = int(out.shape[2])
        out[0, weld_id, : min(width, values.size)] = values[: min(width, values.size)]
        return out
    if out.ndim == 2:
        if weld_id < 0 or weld_id >= int(out.shape[1]):
            raise RuntimeError(f"Warp eq_data weld id {weld_id} is outside shape {out.shape}")
        cell = out[0, weld_id]
        if np.asarray(cell).ndim == 0:
            raise RuntimeError(
                f"Warp eq_data shape {out.shape} dtype {out.dtype} is not a vector row"
            )
        width = int(np.asarray(cell).size)
        out[0, weld_id] = values[:width]
        return out
    raise RuntimeError(f"Unexpected Warp eq_data shape {out.shape} dtype {out.dtype}")


def _sync_weld_eq_data_to_warp(sim: Any, weld_id: int, eq_row: np.ndarray) -> None:
    """Copy one solver weld row into ``mjw_model.eq_data`` in place."""
    arrays = _warp_equality_arrays(sim)
    if arrays is None:
        return
    eq_data, _eq_active = arrays
    host = _write_eq_data_row(np.asarray(eq_data.numpy()), weld_id, eq_row)
    _assign_warp_array(sim, eq_data, host)


def _sync_weld_eq_active_to_warp(sim: Any, weld_id: int, active: bool) -> None:
    """Copy one solver weld flag into ``mjw_data.eq_active`` in place."""
    arrays = _warp_equality_arrays(sim)
    if arrays is None:
        return
    _eq_data, eq_active = arrays
    host = np.array(eq_active.numpy(), copy=True)
    if host.ndim != 2:
        raise RuntimeError(f"Unexpected Warp eq_active shape {host.shape} dtype {host.dtype}")
    if weld_id < 0 or weld_id >= int(host.shape[1]):
        raise RuntimeError(f"Warp eq_active weld id {weld_id} is outside shape {host.shape}")
    if host.dtype == np.bool_ or host.dtype == bool:
        host[0, weld_id] = bool(active)
    else:
        host[0, weld_id] = 1 if active else 0
    _assign_warp_array(sim, eq_active, host)


_WELD_BODIES = {
    "left_grasp": ("left_wrist_3_link", "box"),
    "right_grasp": ("right_wrist_3_link", "box"),
}


def _resolve_eq_id(mj_model: Any, name: str) -> int:
    exact = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, name))
    if exact >= 0:
        return exact
    matches = []
    for index in range(int(mj_model.neq)):
        label = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, index) or ""
        if solver_label_matches(label, name):
            matches.append(index)
    if len(matches) == 1:
        return matches[0]
    bodies = _WELD_BODIES.get(name)
    if bodies is not None:
        body_a = _resolve_body_id(mj_model, bodies[0])
        body_b = _resolve_body_id(mj_model, bodies[1])
        pair_matches = []
        for index in range(int(mj_model.neq)):
            obj1 = int(mj_model.eq_obj1id[index])
            obj2 = int(mj_model.eq_obj2id[index])
            if {obj1, obj2} == {body_a, body_b}:
                pair_matches.append(index)
        if len(pair_matches) == 1:
            return pair_matches[0]
        raise RuntimeError(f"Equality {name!r} body-pair matched {pair_matches} on the solver model")
    raise RuntimeError(f"Equality {name!r} was not found on the solver model")


def solver_label_matches(label: str, token: str) -> bool:
    """Return True if a Newton label ends with ``token`` or ``token_<index>``.

    Compact solver geoms keep slash paths such as ``.../box_geom_36``. Newton
    CPU body labels flatten the same path with underscores, for example
    ``MuJoCo Model_worldbody_box``. Both forms must resolve. Callers that need
    a unique body still reject multiple matches.
    """
    if not label or not token:
        return False
    text = str(label)
    if re.search(rf"(^|/){re.escape(token)}(_\d+)?$", text) is not None:
        return True
    leaf = text.split("/")[-1]
    return re.search(rf"(^|_){re.escape(token)}(_\d+)?$", leaf) is not None


def _resolve_body_id(mj_model: Any, name: str) -> int:
    exact = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name))
    if exact >= 0:
        return exact
    matches = []
    for index in range(int(mj_model.nbody)):
        label = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
        if solver_label_matches(label, name):
            matches.append(index)
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(f"Body {name!r} matched {matches} on the solver model")


class DualArmRuntime:
    """Simulation facade for Lab 6 stages."""

    def __init__(self, sim: Any, analytical: AnalyticalModel, bundle: SceneBundle, graphed: int = 0, record: bool = False) -> None:
        self.sim = sim
        self.analytical = analytical
        self.bundle = bundle
        self.graphed = int(graphed)
        self.record = bool(record)
        self.t = 0.0
        self.ncon_max = 0
        self.log_q: list[np.ndarray] = []
        self.log_box: list[np.ndarray] = []
        self._graph = None
        if self.graphed == 1:
            from labs.lab_02_ur5e_cube.run import _capture_step_graph

            self._graph = _capture_step_graph(sim)

    def step_pd(self, controller: DualArmJointPD, q_left: np.ndarray, q_right: np.ndarray) -> None:
        qpos = self.sim.get_qpos()
        qvel = self.sim.get_qvel()
        tau_left, tau_right = controller.compute(qpos, qvel, q_left, q_right)
        length, velocity = live_actuator_state(self.sim)
        mj_model = self.bundle.mj_model
        if hasattr(self.sim, "solver"):
            solver_model = getattr(self.sim.solver, "mj_model", None)
            if solver_model is not None:
                mj_model = solver_model
        ctrl = dual_arm_torques_to_ctrl(mj_model, tau_left, tau_right, length, velocity)
        if self._graph is None:
            self.sim.step(ctrl)
        else:
            from labs.lab_02_ur5e_cube.run import _capture_step_graph, _launch_graphed_step

            if bool(getattr(self.sim, "_cuda_graph_stale", False)):
                self._graph = _capture_step_graph(self.sim)
                self.sim._cuda_graph_stale = False
            _launch_graphed_step(self.sim, ctrl, self._graph)
            note_step = getattr(self.sim, "note_solver_step", None)
            if callable(note_step):
                note_step()
        self.t += DT
        ncon = live_ncon(self.sim)
        self.ncon_max = max(self.ncon_max, ncon)
        if self.record:
            q_now = self.sim.get_qpos()
            box_pos, _rot = box_pose_from_qpos(q_now)
            self.log_q.append(q_now.copy())
            self.log_box.append(box_pos)


def rotation_error_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """Return the rotation angle between two matrices in degrees."""
    rel = np.asarray(rot_a).T @ np.asarray(rot_b)
    trace = float(np.clip(np.trace(rel), -1.0, 3.0))
    angle = float(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    return float(np.degrees(angle))


class BimanualStateMachine:
    """APPROACH -> CLOSE -> GRASP -> LIFT -> CARRY -> PLACE pipeline."""

    PHASE_MAX_TIME = 5.0
    SETTLE_THRESHOLD = 0.005
    SETTLE_DURATION = 0.15
    GRASP_HOLD_TIME = 0.15
    PLACE_HOLD_TIME = 0.15

    def __init__(
        self,
        runtime: DualArmRuntime,
        dual: DualArmModel,
        controller: DualArmJointPD,
    ) -> None:
        self.rt = runtime
        self.dual = dual
        self.controller = controller
        self.state = State.APPROACH
        self.q_target_left = Q_HOME_LEFT.copy()
        self.q_target_right = Q_HOME_RIGHT.copy()
        self.box_init_pos: np.ndarray | None = None
        self.box_trajectory: list[np.ndarray] = []
        self.state_log: list[State] = []
        self.lift_dz = 0.0
        self.carry_dy = 0.0

    def _box_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return box_pose_from_qpos(self.rt.sim.get_qpos())

    def _step(self) -> None:
        self.rt.step_pd(self.controller, self.q_target_left, self.q_target_right)
        box_pos, _rot = self._box_pose()
        self.box_trajectory.append(box_pos)
        self.state_log.append(self.state)

    def _hold(self, duration: float) -> None:
        for _ in range(int(duration / DT)):
            self._step()

    def _run_pd_until_settle(self, max_time: float = PHASE_MAX_TIME, ramp_time: float = 2.0) -> dict[str, float | None]:
        n_max = int(max_time / DT)
        n_settle_req = int(self.SETTLE_DURATION / DT)
        n_ramp = int(ramp_time / DT)
        left_count = 0
        right_count = 0
        vel_count = 0
        left_time = None
        right_time = None
        qpos = self.rt.sim.get_qpos()
        q_start_left = qpos[LEFT_JOINT_SLICE].copy()
        q_start_right = qpos[RIGHT_JOINT_SLICE].copy()
        q_final_left = self.q_target_left.copy()
        q_final_right = self.q_target_right.copy()
        for step in range(n_max):
            alpha = min(1.0, (step + 1) / n_ramp) if n_ramp > 0 else 1.0
            alpha_smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            self.q_target_left = q_start_left + alpha_smooth * (q_final_left - q_start_left)
            self.q_target_right = q_start_right + alpha_smooth * (q_final_right - q_start_right)
            self._step()
            t_now = (step + 1) * DT
            q_now = self.rt.sim.get_qpos()
            err_left = float(np.max(np.abs(q_final_left - q_now[LEFT_JOINT_SLICE])))
            err_right = float(np.max(np.abs(q_final_right - q_now[RIGHT_JOINT_SLICE])))
            left_count = left_count + 1 if err_left < self.SETTLE_THRESHOLD else 0
            right_count = right_count + 1 if err_right < self.SETTLE_THRESHOLD else 0
            if left_time is None and left_count >= n_settle_req:
                left_time = t_now - self.SETTLE_DURATION
            if right_time is None and right_count >= n_settle_req:
                right_time = t_now - self.SETTLE_DURATION
            if alpha >= 1.0:
                qvel = self.rt.sim.get_qvel()
                vel_left = float(np.max(np.abs(qvel[LEFT_JOINT_SLICE])))
                vel_right = float(np.max(np.abs(qvel[RIGHT_JOINT_SLICE])))
                vel_count = vel_count + 1 if (vel_left < 0.02 and vel_right < 0.02) else 0
            else:
                vel_count = 0
            if (left_time is not None and right_time is not None) or vel_count >= n_settle_req:
                self.q_target_left = q_final_left.copy()
                self.q_target_right = q_final_right.copy()
                for _ in range(int(0.1 / DT)):
                    self._step()
                break
        self.q_target_left = q_final_left.copy()
        self.q_target_right = q_final_right.copy()
        return {"left_settle_time": left_time, "right_settle_time": right_time}

    def _solve_pair(
        self,
        left_pos: np.ndarray,
        left_rot: np.ndarray,
        right_pos: np.ndarray,
        right_rot: np.ndarray,
        q_prev_left: np.ndarray,
        q_prev_right: np.ndarray,
        collision_free: bool,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        model = self.rt.bundle.mj_model
        if collision_free:
            q_left, ok_left = find_collision_free_ik(
                self.dual, "left", left_pos, left_rot, Q_HOME_LEFT, model, q_prev_right, q_init=q_prev_left, seed=seed
            )
            q_right, ok_right = find_collision_free_ik(
                self.dual, "right", right_pos, right_rot, Q_HOME_RIGHT, model, q_prev_left, q_init=q_prev_right, seed=seed + 1
            )
        else:
            q_left_raw, ok_left, _info = self.dual.ik("left", left_pos, left_rot, q_init=q_prev_left, q_other=q_prev_right, n_restarts=10)
            q_right_raw, ok_right, _info = self.dual.ik("right", right_pos, right_rot, q_init=q_prev_right, q_other=q_prev_left, n_restarts=10)
            q_left = wrap_joints(q_left_raw, Q_HOME_LEFT) if ok_left else None
            q_right = wrap_joints(q_right_raw, Q_HOME_RIGHT) if ok_right else None
        if not ok_left or not ok_right or q_left is None or q_right is None:
            return q_prev_left, q_prev_right, False
        return q_left, q_right, True

    def run(self) -> dict[str, Any]:
        """Execute the full cooperative carry and return gate metrics."""
        self.rt.sim.reset(lab6_home_qpos(self.rt.bundle))
        self.box_init_pos = self._box_pose()[0]
        self._hold(0.25)
        self.state = State.APPROACH
        box_pos, box_rot = self._box_pose()
        left_app, left_app_rot, right_app, right_app_rot = compute_ee_targets_from_box(box_pos, box_rot, APPROACH_STANDOFF)
        q_left_app, ok_left_app = find_collision_free_ik(
            self.dual, "left", left_app, left_app_rot, Q_HOME_LEFT, self.rt.bundle.mj_model, Q_HOME_RIGHT, seed=12345
        )
        q_right_app, ok_right_app = find_collision_free_ik(
            self.dual, "right", right_app, right_app_rot, Q_HOME_RIGHT, self.rt.bundle.mj_model, Q_HOME_LEFT, seed=12345
        )
        if not ok_left_app or not ok_right_app or q_left_app is None or q_right_app is None:
            raise RuntimeError(f"Approach IK failed: left={ok_left_app}, right={ok_right_app}")
        left_grasp, left_grasp_rot, right_grasp, right_grasp_rot = compute_ee_targets_from_box(box_pos, box_rot, GRASP_STANDOFF)
        q_left_grasp, ok_left_grasp = find_collision_free_ik(
            self.dual,
            "left",
            left_grasp,
            left_grasp_rot,
            Q_HOME_LEFT,
            self.rt.bundle.mj_model,
            q_right_app,
            q_init=q_left_app,
            seed=12345,
        )
        q_right_grasp, ok_right_grasp = find_collision_free_ik(
            self.dual,
            "right",
            right_grasp,
            right_grasp_rot,
            Q_HOME_RIGHT,
            self.rt.bundle.mj_model,
            q_left_app,
            q_init=q_right_app,
            seed=12345,
        )
        if not ok_left_grasp or not ok_right_grasp or q_left_grasp is None or q_right_grasp is None:
            raise RuntimeError(f"Grasp IK failed: left={ok_left_grasp}, right={ok_right_grasp}")
        self.q_target_left = q_left_app
        self.q_target_right = q_right_app
        self._run_pd_until_settle()
        self.q_target_left = q_left_grasp
        self.q_target_right = q_right_grasp
        self._run_pd_until_settle()

        self.state = State.CLOSE
        left_close, left_close_rot, right_close, right_close_rot = compute_ee_targets_from_box(
            box_pos, box_rot, -CONTACT_PENETRATION
        )
        q_left_close, q_right_close, ok_close = self._solve_pair(
            left_close, left_close_rot, right_close, right_close_rot, q_left_grasp, q_right_grasp, False, 12345
        )
        if not ok_close:
            raise RuntimeError("CLOSE IK failed")
        self.q_target_left = q_left_close
        self.q_target_right = q_right_close
        self._run_pd_until_settle(max_time=4.0)
        self._hold(0.15)

        self.state = State.GRASP
        set_weld_relpose(self.rt.sim, "left_grasp", "left_wrist_3_link", "box")
        set_weld_relpose(self.rt.sim, "right_grasp", "right_wrist_3_link", "box")
        set_weld_active(self.rt.sim, "left_grasp", True)
        set_weld_active(self.rt.sim, "right_grasp", True)
        self._hold(self.GRASP_HOLD_TIME)

        self.state = State.LIFT
        lifted = self._box_pose()[0] + np.array([0.0, 0.0, LIFT_DZ])
        left_lift, left_lift_rot, right_lift, right_lift_rot = compute_ee_targets_from_box(
            lifted, self._box_pose()[1], -CONTACT_PENETRATION
        )
        q_left_lift, q_right_lift, ok_lift = self._solve_pair(
            left_lift, left_lift_rot, right_lift, right_lift_rot, self.q_target_left, self.q_target_right, False, 42
        )
        if not ok_lift:
            raise RuntimeError("LIFT IK failed")
        self.q_target_left = q_left_lift
        self.q_target_right = q_right_lift
        self._run_pd_until_settle()
        self.lift_dz = float(self._box_pose()[0][2] - self.box_init_pos[2])

        self.state = State.CARRY
        carried = self._box_pose()[0] + np.array([0.0, CARRY_DY, 0.0])
        left_carry, left_carry_rot, right_carry, right_carry_rot = compute_ee_targets_from_box(
            carried, self._box_pose()[1], -CONTACT_PENETRATION
        )
        q_left_carry, q_right_carry, ok_carry = self._solve_pair(
            left_carry, left_carry_rot, right_carry, right_carry_rot, self.q_target_left, self.q_target_right, False, 42
        )
        if not ok_carry:
            raise RuntimeError("CARRY IK failed")
        self.q_target_left = q_left_carry
        self.q_target_right = q_right_carry
        self._run_pd_until_settle()
        self.carry_dy = float(self._box_pose()[0][1] - self.box_init_pos[1])

        self.state = State.PLACE
        current = self._box_pose()[0]
        placed = np.array([current[0], current[1], PLACE_Z], dtype=np.float64)
        left_place, left_place_rot, right_place, right_place_rot = compute_ee_targets_from_box(
            placed, self._box_pose()[1], -CONTACT_PENETRATION
        )
        q_left_place, q_right_place, ok_place = self._solve_pair(
            left_place, left_place_rot, right_place, right_place_rot, self.q_target_left, self.q_target_right, False, 42
        )
        if not ok_place:
            raise RuntimeError("PLACE IK failed")
        self.q_target_left = q_left_place
        self.q_target_right = q_right_place
        self._run_pd_until_settle()
        set_weld_active(self.rt.sim, "left_grasp", False)
        set_weld_active(self.rt.sim, "right_grasp", False)
        withdraw_pos, withdraw_rot = self._box_pose()
        left_w, left_w_rot, right_w, right_w_rot = compute_ee_targets_from_box(withdraw_pos, withdraw_rot, APPROACH_STANDOFF)
        q_left_w, q_right_w, ok_withdraw = self._solve_pair(
            left_w, left_w_rot, right_w, right_w_rot, self.q_target_left, self.q_target_right, False, 42
        )
        if ok_withdraw:
            self.q_target_left = q_left_w
            self.q_target_right = q_right_w
        self._run_pd_until_settle(max_time=4.0)
        self._hold(self.PLACE_HOLD_TIME)
        self.state = State.DONE
        box_final, box_final_rot = self._box_pose()
        traj = np.stack(self.box_trajectory, axis=0) if self.box_trajectory else np.zeros((0, 3))
        states = self.state_log
        lift_mask = np.array([state in (State.LIFT, State.CARRY) for state in states], dtype=bool)
        carry_mask = np.array([state == State.CARRY for state in states], dtype=bool)
        max_lift = float(traj[lift_mask, 2].max() - self.box_init_pos[2]) if lift_mask.any() else 0.0
        max_carry = float(traj[carry_mask, 1].max() - self.box_init_pos[1]) if carry_mask.any() else 0.0
        place_dz = float(abs(box_final[2] - self.box_init_pos[2]))
        rot_err = rotation_error_deg(np.eye(3), box_final_rot)
        return {
            "box_init_pos": self.box_init_pos,
            "box_final_pos": box_final,
            "lift_dz_m": max_lift,
            "carry_dy_m": max_carry,
            "place_dz_m": place_dz,
            "rot_err_deg": rot_err,
            "ncon_max": int(self.rt.ncon_max),
            "duration_s": float(self.rt.t),
            "passed": bool(
                max_lift >= M4_LIFT_GATE_M
                and max_carry >= M4_CARRY_GATE_M
                and place_dz < M4_PLACE_GATE_M
                and rot_err < M4_ROT_GATE_DEG
            ),
        }
