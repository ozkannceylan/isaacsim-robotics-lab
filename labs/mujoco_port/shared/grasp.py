"""Lab 5 pick-and-place helpers: grasp IK, collision checks, gripper, and state machine.

The source lab used a custom parallel-jaw gripper and Pinocchio. This port uses
Menagerie UR5e + Robotiq 2F-85, MuJoCo analytical FK / Jacobian / gravity, and
the Lab 4 RRT* planner. Scene geometry, grasp heights, gains, and the 30 mm
place gate match ``lab-5-grasping-manipulation`` at ``bccdbd14``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable

import mujoco
import numpy as np

from shared.analytical import AnalyticalModel
from shared.lab34_runtime import (
    contact_pairs_with_distance,
    live_ncon,
    sim_arm_torques_to_ctrl,
)
from shared.planning import RRTStarPlanner, parameterize_topp_ra, shortcut_path
from shared.robotiq import (
    ACC_LIMITS,
    DT,
    GRIPPER_OPEN_CTRL,
    NUM_ARM_JOINTS,
    Q_HOME,
    VELOCITY_LIMITS,
    arm_qpos,
    arm_qvel,
    clip_torques,
    gravity_torque,
    pad_arm_qpos,
    site_jacobian_arm,
    site_pose,
)
from shared.scenes import (
    LAB5_BOX_A_POS,
    LAB5_BOX_B_POS,
    LAB5_BOX_HALF,
    LAB5_TABLE_TOP_Z,
    SceneBundle,
)

PREGRASP_CLEARANCE = 0.15
PLACE_TOL_MM = 30.0
GRIPPER_CLOSED_CTRL = 200.0
KP_JOINT = 400.0
KD_JOINT = 40.0
KP_CART = 600.0
KD_CART = 60.0
ROT_STIFFNESS = 20.0
ROT_DAMPING = 2.0
Q_PREGRASP_SEED = np.array([-2.96, -1.80, 1.50, -1.28, -1.57, -1.39], dtype=np.float64)
JOINT_LOWER = np.full(NUM_ARM_JOINTS, -2.0 * math.pi)
JOINT_UPPER = np.full(NUM_ARM_JOINTS, 2.0 * math.pi)
BOX_QPOS_ADR = 14
BOX_DOF_ADR = 14


def rotation_log(rot_err: np.ndarray) -> np.ndarray:
    """Return the world-frame rotation vector of ``rot_err`` via a stable log map."""
    rot = np.asarray(rot_err, dtype=np.float64).reshape(3, 3)
    cos = float(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cos))
    skew = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]],
        dtype=np.float64,
    )
    if angle < 1.0e-8:
        return 0.5 * skew
    if abs(angle - math.pi) < 1.0e-6:
        axis = np.array([rot[0, 0] + 1.0, rot[1, 1] + 1.0, rot[2, 2] + 1.0], dtype=np.float64)
        if float(np.max(np.abs(axis))) < 1.0e-8:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1.0e-12)
        return angle * axis
    return (angle / (2.0 * math.sin(angle))) * skew


def nearest_joint_branch(
    q: np.ndarray,
    q_ref: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> np.ndarray:
    """Shift each revolute joint by multiples of 2 pi toward ``q_ref``."""
    lo = JOINT_LOWER if lower is None else np.asarray(lower, dtype=np.float64)
    hi = JOINT_UPPER if upper is None else np.asarray(upper, dtype=np.float64)
    out = np.asarray(q, dtype=np.float64).copy()
    ref = np.asarray(q_ref, dtype=np.float64)
    for joint in range(out.size):
        best = float(out[joint])
        for step in (-1, 1):
            cand = float(out[joint]) + 2.0 * math.pi * step
            if cand < lo[joint] - 1.0e-9 or cand > hi[joint] + 1.0e-9:
                continue
            if abs(cand - ref[joint]) < abs(best - ref[joint]):
                best = cand
        out[joint] = best
    return out


def solve_grasp_ik(
    analytical: AnalyticalModel,
    x_target: np.ndarray,
    rot_target: np.ndarray,
    q_init: np.ndarray,
    max_iter: int = 300,
    tol: float = 1.0e-4,
    alpha: float = 0.5,
    lambda_sq: float = 1.0e-4,
) -> np.ndarray | None:
    """Solve 6D IK on ``2f85_pinch`` with a Lie-algebra orientation error."""
    q = arm_qpos(q_init)
    target = np.asarray(x_target, dtype=np.float64).reshape(3)
    rot_des = np.asarray(rot_target, dtype=np.float64).reshape(3, 3)
    for _ in range(int(max_iter)):
        pos, rot = site_pose(analytical, q)
        err = np.concatenate([target - pos, rotation_log(rot_des @ rot.T)])
        if float(np.linalg.norm(err)) < tol:
            return q
        jac = site_jacobian_arm(analytical, q)
        jjt = jac @ jac.T + float(lambda_sq) * np.eye(6)
        dq = float(alpha) * jac.T @ np.linalg.solve(jjt, err)
        q = np.clip(q + dq, JOINT_LOWER, JOINT_UPPER)
    return None


def topdown_rotation(analytical: AnalyticalModel) -> np.ndarray:
    """Return the pinch-site orientation at ``Q_HOME`` (tool Z points world -Z)."""
    _pos, rot = site_pose(analytical, Q_HOME)
    return rot.copy()


def park_box_qpos(qpos: np.ndarray) -> np.ndarray:
    """Move the grasp cube far from the table so collision checks ignore it."""
    out = np.asarray(qpos, dtype=np.float64).copy()
    if out.size > BOX_QPOS_ADR + 6:
        out[BOX_QPOS_ADR : BOX_QPOS_ADR + 3] = (2.0, 2.0, 0.5)
        out[BOX_QPOS_ADR + 3 : BOX_QPOS_ADR + 7] = (1.0, 0.0, 0.0, 0.0)
    return out


class GraspCollisionChecker:
    """Lab 5 collision checker that parks the cube and ignores intra-gripper pairs."""

    def __init__(self, bundle: SceneBundle) -> None:
        self.bundle = bundle
        self.mj_model = bundle.mj_model
        self.mj_data = mujoco.MjData(self.mj_model)
        self._body_names = [
            mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            for body_id in range(self.mj_model.nbody)
        ]
        self._box_bid = int(mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "grasp_box"))
        self._robot_bids = set()
        base_bid = int(mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "base"))
        for body_id in range(self.mj_model.nbody):
            parent = body_id
            while parent != 0:
                if parent == base_bid:
                    self._robot_bids.add(body_id)
                    break
                parent = int(self.mj_model.body_parentid[parent])

    def _tree_distance(self, body1: int, body2: int) -> int:
        chain: list[int] = []
        parent = body1
        while parent != 0:
            chain.append(parent)
            parent = int(self.mj_model.body_parentid[parent])
        chain.append(0)
        parent = body2
        hops = 0
        while parent not in chain:
            parent = int(self.mj_model.body_parentid[parent])
            hops += 1
        return hops + chain.index(parent)

    def is_collision_free(self, q: np.ndarray) -> bool:
        """Return True if the arm at ``q`` is free of table, floor, and self contacts."""
        data = self.mj_data
        data.qpos[:] = park_box_qpos(pad_arm_qpos(self.mj_model, q))
        data.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, data)
        for contact_id in range(int(data.ncon)):
            contact = data.contact[contact_id]
            if float(contact.dist) >= 0.0:
                continue
            body1 = int(self.mj_model.geom_bodyid[int(contact.geom1)])
            body2 = int(self.mj_model.geom_bodyid[int(contact.geom2)])
            if self._box_bid in (body1, body2):
                continue
            robot1 = body1 in self._robot_bids
            robot2 = body2 in self._robot_bids
            if robot1 and robot2:
                name1 = self._body_names[body1]
                name2 = self._body_names[body2]
                if name1.startswith("2f85_") and name2.startswith("2f85_"):
                    continue
                if self._tree_distance(body1, body2) <= 1:
                    continue
                return False
            if robot1 or robot2:
                return False
        return True

    def is_path_free(self, q1: np.ndarray, q2: np.ndarray, resolution: float = 0.05) -> bool:
        """Discretised straight-line check with the Lab 4 planner contract."""
        diff = np.asarray(q2, dtype=np.float64) - np.asarray(q1, dtype=np.float64)
        dist = float(np.linalg.norm(diff))
        if dist < 1.0e-9:
            return self.is_collision_free(q1)
        n_steps = max(2, int(np.ceil(dist / resolution)) + 1)
        for index in range(n_steps):
            if not self.is_collision_free(q1 + (index / (n_steps - 1)) * diff):
                return False
        return True


@dataclass
class GraspConfigs:
    """Joint configurations for each pick-and-place phase."""

    q_home: np.ndarray
    q_pregrasp: np.ndarray
    q_grasp: np.ndarray
    q_preplace: np.ndarray
    q_place: np.ndarray
    R_topdown: np.ndarray


def compute_grasp_configs(
    analytical: AnalyticalModel,
    collision_checker: GraspCollisionChecker | None = None,
    box_a_pos: np.ndarray | None = None,
    box_b_pos: np.ndarray | None = None,
) -> GraspConfigs:
    """Compute collision-checked IK configs for the Lab 5 pick-and-place cycle."""
    box_a = LAB5_BOX_A_POS if box_a_pos is None else np.asarray(box_a_pos, dtype=np.float64)
    box_b = LAB5_BOX_B_POS if box_b_pos is None else np.asarray(box_b_pos, dtype=np.float64)
    rot = topdown_rotation(analytical)

    def _solve(name: str, target: np.ndarray, seeds: list[np.ndarray], branch_ref: np.ndarray | None) -> np.ndarray:
        last_reason = "no seed converged"
        rng = np.random.default_rng(0)
        restarts = [rng.uniform(-np.pi, np.pi, NUM_ARM_JOINTS) for _ in range(40)]
        for seed in [*seeds, *restarts]:
            q_sol = solve_grasp_ik(analytical, target, rot, seed)
            if q_sol is None:
                last_reason = "IK did not converge"
                continue
            achieved, _rot = site_pose(analytical, q_sol)
            err_m = float(np.linalg.norm(target - achieved))
            if err_m > 5.0e-3:
                last_reason = f"position error {err_m * 1000:.1f} mm > 5 mm"
                continue
            if branch_ref is not None:
                q_sol = nearest_joint_branch(q_sol, branch_ref)
            if collision_checker is not None and not collision_checker.is_collision_free(q_sol):
                last_reason = "solution branch collides with scene"
                continue
            return q_sol
        raise RuntimeError(f"IK failed for '{name}' target at {target.tolist()}: {last_reason}")

    pregrasp_target = box_a + np.array([0.0, 0.0, PREGRASP_CLEARANCE])
    q_pregrasp = _solve("pregrasp", pregrasp_target, [Q_PREGRASP_SEED, Q_HOME], None)
    q_grasp = _solve("grasp", box_a, [q_pregrasp, Q_HOME], q_pregrasp)
    delta_pan = float(np.arctan2(box_b[1], box_b[0]) - np.arctan2(box_a[1], box_a[0]))
    swing_plus = q_pregrasp.copy()
    swing_plus[0] += delta_pan
    swing_plus[5] += delta_pan
    swing_minus = q_pregrasp.copy()
    swing_minus[0] += delta_pan
    swing_minus[5] -= delta_pan
    q_mirror = q_pregrasp.copy()
    q_mirror[0] = -q_mirror[0]
    preplace_target = box_b + np.array([0.0, 0.0, PREGRASP_CLEARANCE])
    q_preplace = _solve(
        "preplace",
        preplace_target,
        [swing_plus, swing_minus, q_mirror, q_pregrasp, Q_HOME],
        q_pregrasp,
    )
    q_place = _solve("place", box_b, [q_preplace, swing_plus, swing_minus, q_mirror], q_preplace)
    return GraspConfigs(
        q_home=Q_HOME.copy(),
        q_pregrasp=q_pregrasp,
        q_grasp=q_grasp,
        q_preplace=q_preplace,
        q_place=q_place,
        R_topdown=rot,
    )


def gripper_box_contact(sim: Any) -> bool:
    """Return True if a Robotiq pad or finger geom contacts the grasp cube."""
    if live_ncon(sim) == 0:
        return False
    for name1, name2, _dist in contact_pairs_with_distance(sim):
        joined = f"{name1} {name2}"
        if "box_geom" not in joined and "grasp_box" not in joined:
            continue
        if "2f85_" in joined or "pad" in joined:
            return True
    return False


def box_touched_down(sim: Any) -> bool:
    """Return True if the grasp cube contacts the table, pad, or floor."""
    if live_ncon(sim) == 0:
        return False
    landing = ("table", "target", "floor")
    for name1, name2, dist in contact_pairs_with_distance(sim):
        if dist > 0.0:
            continue
        joined = f"{name1} {name2}"
        if "box_geom" not in joined and "grasp_box" not in joined:
            continue
        if any(token in joined for token in landing):
            return True
    return False


def box_pose_from_qpos(qpos: np.ndarray) -> np.ndarray:
    """Return the grasp-cube XYZ from the free-joint prefix of ``qpos``."""
    return np.asarray(qpos, dtype=np.float64).reshape(-1)[BOX_QPOS_ADR : BOX_QPOS_ADR + 3].copy()


class State(Enum):
    """Lab 5 pick-and-place states, matching the source cycle."""

    IDLE = auto()
    PLAN_APPROACH = auto()
    EXEC_APPROACH = auto()
    DESCEND = auto()
    CLOSE = auto()
    LIFT = auto()
    PLAN_TRANSPORT = auto()
    EXEC_TRANSPORT = auto()
    DESCEND_PLACE = auto()
    RELEASE = auto()
    RETRACT = auto()
    DONE = auto()


class GraspRuntime:
    """Simulation facade used by the Lab 5 state machine."""

    def __init__(
        self,
        sim: Any,
        analytical: AnalyticalModel,
        bundle: SceneBundle,
        graphed: int = 0,
        record: bool = False,
    ) -> None:
        self.sim = sim
        self.analytical = analytical
        self.bundle = bundle
        self.graphed = int(graphed)
        self.record = bool(record)
        self.gripper_ctrl = GRIPPER_OPEN_CTRL
        self.t = 0.0
        self.ncon_max = 0
        self.log_q: list[np.ndarray] = []
        self.log_ee: list[np.ndarray] = []
        self.log_box: list[np.ndarray] = []
        self.log_state: list[str] = []
        self._graph = None
        if self.graphed == 1:
            from labs.lab_02_ur5e_cube.run import _capture_step_graph

            self._graph = _capture_step_graph(sim)

    def q_arm(self) -> np.ndarray:
        return arm_qpos(self.sim.get_qpos())

    def qd_arm(self) -> np.ndarray:
        return arm_qvel(self.sim.get_qvel())

    def box_pos(self) -> np.ndarray:
        return box_pose_from_qpos(self.sim.get_qpos())

    def pinch_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return site_pose(self.analytical, self.q_arm())

    def step_tau(self, tau: np.ndarray, state_name: str) -> None:
        ctrl = sim_arm_torques_to_ctrl(self.sim, clip_torques(tau), gripper_ctrl=self.gripper_ctrl)
        if self._graph is None:
            self.sim.step(ctrl)
        else:
            from labs.lab_02_ur5e_cube.run import _launch_graphed_step

            _launch_graphed_step(self.sim, ctrl, self._graph)
            note_step = getattr(self.sim, "note_solver_step", None)
            if callable(note_step):
                note_step()
        self.t += DT
        ncon = live_ncon(self.sim)
        self.ncon_max = max(self.ncon_max, ncon)
        if self.record:
            qpos = self.sim.get_qpos()
            ee, _rot = site_pose(self.analytical, arm_qpos(qpos))
            self.log_q.append(qpos.copy())
            self.log_ee.append(ee)
            self.log_box.append(box_pose_from_qpos(qpos))
            self.log_state.append(state_name)


class GraspStateMachine:
    """Pick-and-place state machine driven by a ``GraspRuntime``."""

    DESCEND_DURATION = 3.0
    LIFT_DURATION = 2.0
    SETTLE_STEPS = 500
    GRIPPER_WAIT_DURATION = 1.5
    DESCEND_SPEED = 0.02
    LIFT_SPEED = 0.05
    JOINT_SETTLE_TOL = 0.010
    JOINT_SETTLE_VEL = 0.050
    JOINT_SETTLE_TIMEOUT = 3.0
    CART_SETTLE_TOL = 0.003
    CART_SETTLE_TIMEOUT = 3.0

    def __init__(
        self,
        runtime: GraspRuntime,
        grasp_cfgs: GraspConfigs,
        collision_checker: GraspCollisionChecker,
        kp_joint: float = KP_JOINT,
        kd_joint: float = KD_JOINT,
        kp_cart: float = KP_CART,
        kd_cart: float = KD_CART,
    ) -> None:
        self.rt = runtime
        self.cfgs = grasp_cfgs
        self.cc = collision_checker
        self.kp_joint = float(kp_joint)
        self.kd_joint = float(kd_joint)
        self.kp_cart = float(kp_cart)
        self.kd_cart = float(kd_cart)
        self.state = State.IDLE
        self._planner = RRTStarPlanner(
            self.cc,
            step_size=0.3,
            goal_bias=0.15,
            rewire_radius=1.0,
            goal_tolerance=0.15,
        )
        self.contact_during_close = False
        self.lift_box_z = float("nan")

    def run(self, mode: str = "cycle") -> dict[str, Any]:
        """Execute the pick-and-place cycle or a grasp-lift smoke path."""
        q_home = pad_arm_qpos(self.rt.bundle.mj_model, Q_HOME)
        q_home[BOX_QPOS_ADR : BOX_QPOS_ADR + 3] = LAB5_BOX_A_POS
        q_home[BOX_QPOS_ADR + 3 : BOX_QPOS_ADR + 7] = (1.0, 0.0, 0.0, 0.0)
        self.rt.sim.reset(q_home)
        self.rt.gripper_ctrl = GRIPPER_OPEN_CTRL
        self.state = State.PLAN_APPROACH
        self._plan_and_execute(self.cfgs.q_pregrasp, vel_scale=0.5, acc_scale=0.4)
        self.state = State.DESCEND
        self._cartesian_move(self.cfgs.q_grasp, mode="descend")
        self.state = State.CLOSE
        self._close_gripper()
        self.state = State.LIFT
        self._cartesian_move(None, mode="lift")
        self.lift_box_z = float(self.rt.box_pos()[2])
        if mode == "grasp":
            self.state = State.DONE
            return self._result()
        self.state = State.PLAN_TRANSPORT
        self._plan_and_execute(self.cfgs.q_preplace, vel_scale=0.22, acc_scale=0.15)
        self.state = State.DESCEND_PLACE
        self._cartesian_move(self.cfgs.q_place, mode="descend", stop_on_box_touchdown=True)
        self.state = State.RELEASE
        self._open_gripper()
        self.state = State.RETRACT
        self._cartesian_move(None, mode="lift")
        self._plan_and_execute(Q_HOME, vel_scale=0.5, acc_scale=0.4)
        self.state = State.DONE
        return self._result()

    def _result(self) -> dict[str, Any]:
        box_final = self.rt.box_pos()
        lateral_err_mm = float(np.linalg.norm(box_final[:2] - LAB5_BOX_B_POS[:2]) * 1000.0)
        return {
            "box_final_pos": box_final,
            "box_lateral_error_mm": lateral_err_mm,
            "transport_ok": bool(lateral_err_mm < PLACE_TOL_MM),
            "lift_box_z": float(self.lift_box_z),
            "contact_during_close": bool(self.contact_during_close),
            "ncon_max": int(self.rt.ncon_max),
            "duration_s": float(self.rt.t),
            "q": np.stack(self.rt.log_q, axis=0) if self.rt.log_q else np.zeros((0, self.rt.bundle.mj_model.nq)),
            "ee_pos": np.stack(self.rt.log_ee, axis=0) if self.rt.log_ee else np.zeros((0, 3)),
            "box_pos": np.stack(self.rt.log_box, axis=0) if self.rt.log_box else np.zeros((0, 3)),
            "state": list(self.rt.log_state),
        }

    def _plan_and_execute(self, q_goal: np.ndarray, vel_scale: float, acc_scale: float) -> None:
        q_start = self.rt.q_arm()
        path = self._planner.plan(q_start, q_goal, max_iter=6000, rrt_star=True, seed=42)
        if path is None:
            raise RuntimeError(f"RRT* failed to find a path from {q_start.tolist()} to {q_goal.tolist()}")
        path = shortcut_path(path, self.cc, max_iter=200, seed=42)
        times, q_traj, qd_traj, _qdd = parameterize_topp_ra(
            path,
            VELOCITY_LIMITS * vel_scale,
            ACC_LIMITS * acc_scale,
            dt=DT,
        )
        self.state = State.EXEC_APPROACH if self.state == State.PLAN_APPROACH else self.state
        self._run_joint_traj(times, q_traj, qd_traj)

    def _run_joint_traj(self, times: np.ndarray, q_traj: np.ndarray, qd_traj: np.ndarray) -> None:
        total_steps = int(times[-1] / DT) + 1
        for step in range(total_steps):
            t_local = step * DT
            q_d = np.array([np.interp(t_local, times, q_traj[:, joint]) for joint in range(NUM_ARM_JOINTS)])
            qd_d = np.array([np.interp(t_local, times, qd_traj[:, joint]) for joint in range(NUM_ARM_JOINTS)])
            self._joint_impedance_step(q_d, qd_d)
        q_goal = q_traj[-1]
        settle_steps = int(self.JOINT_SETTLE_TIMEOUT / DT)
        for _ in range(settle_steps):
            q = self.rt.q_arm()
            qd = self.rt.qd_arm()
            if (
                float(np.max(np.abs(q_goal - q))) < self.JOINT_SETTLE_TOL
                and float(np.max(np.abs(qd))) < self.JOINT_SETTLE_VEL
            ):
                break
            self._joint_impedance_step(q_goal, np.zeros(NUM_ARM_JOINTS))

    def _joint_impedance_step(self, q_d: np.ndarray, qd_d: np.ndarray) -> None:
        q = self.rt.q_arm()
        qd = self.rt.qd_arm()
        q_full = pad_arm_qpos(self.rt.analytical.model, q)
        mass = self.rt.analytical.mass_matrix(q_full)[:NUM_ARM_JOINTS, :NUM_ARM_JOINTS]
        gravity = gravity_torque(self.rt.analytical, q)
        tau = mass @ (self.kp_joint * (q_d - q) + self.kd_joint * (qd_d - qd)) + gravity
        self.rt.step_tau(tau, self.state.name)

    def _cartesian_move(
        self,
        q_target: np.ndarray | None,
        mode: str,
        stop_on_box_touchdown: bool = False,
    ) -> None:
        x_start, rot_start = self.rt.pinch_pose()
        if mode == "descend":
            if q_target is None:
                raise ValueError("descend requires a target configuration")
            x_target, rot_des = site_pose(self.rt.analytical, q_target)
            speed = self.DESCEND_SPEED
        else:
            x_target = x_start + np.array([0.0, 0.0, PREGRASP_CLEARANCE])
            rot_des = rot_start
            speed = self.LIFT_SPEED
        delta = x_target - x_start
        distance = float(np.linalg.norm(delta))
        n_steps = max(int(distance / speed / DT), 1)
        touchdown_count = 0
        touched_down = False
        for step in range(n_steps):
            frac = min((step + 1) / n_steps, 1.0)
            self._cartesian_step(x_start + frac * delta, rot_des)
            if stop_on_box_touchdown:
                touchdown_count = touchdown_count + 1 if box_touched_down(self.rt.sim) else 0
                if touchdown_count >= 30:
                    touched_down = True
                    break
        if not touched_down:
            settle_steps = int(self.CART_SETTLE_TIMEOUT / DT)
            for _ in range(settle_steps):
                x_now, _rot = self.rt.pinch_pose()
                if float(np.linalg.norm(x_target - x_now)) < self.CART_SETTLE_TOL:
                    break
                self._cartesian_step(x_target, rot_des)
                if stop_on_box_touchdown:
                    touchdown_count = touchdown_count + 1 if box_touched_down(self.rt.sim) else 0
                    if touchdown_count >= 30:
                        break
        q_hold = self.rt.q_arm()
        for _ in range(int(0.5 / DT)):
            self._joint_impedance_step(q_hold, np.zeros(NUM_ARM_JOINTS))

    def _cartesian_step(self, x_des: np.ndarray, rot_des: np.ndarray) -> None:
        q = self.rt.q_arm()
        qd = self.rt.qd_arm()
        pos, rot = site_pose(self.rt.analytical, q)
        jac = site_jacobian_arm(self.rt.analytical, q)
        vel = jac @ qd
        pos_err = np.asarray(x_des, dtype=np.float64) - pos
        rot_err = rotation_log(np.asarray(rot_des) @ rot.T)
        wrench = np.concatenate(
            [
                self.kp_cart * pos_err - KD_CART * vel[:3],
                ROT_STIFFNESS * rot_err - ROT_DAMPING * vel[3:],
            ]
        )
        tau = jac.T @ wrench + gravity_torque(self.rt.analytical, q)
        self.rt.step_tau(tau, self.state.name)

    def _close_gripper(self) -> None:
        self.rt.gripper_ctrl = GRIPPER_CLOSED_CTRL
        q_hold = self.rt.q_arm()
        self.contact_during_close = False
        for _ in range(self.SETTLE_STEPS):
            self._joint_impedance_step(q_hold, np.zeros(NUM_ARM_JOINTS))
            if gripper_box_contact(self.rt.sim):
                self.contact_during_close = True
        q_hold = self.rt.q_arm()
        for _ in range(int(self.GRIPPER_WAIT_DURATION / DT)):
            self._joint_impedance_step(q_hold, np.zeros(NUM_ARM_JOINTS))
            if gripper_box_contact(self.rt.sim):
                self.contact_during_close = True

    def _open_gripper(self) -> None:
        self.rt.gripper_ctrl = GRIPPER_OPEN_CTRL
        for _ in range(self.SETTLE_STEPS):
            q = self.rt.q_arm()
            tau = gravity_torque(self.rt.analytical, q)
            self.rt.step_tau(tau, self.state.name)


def lab5_home_qpos(bundle: SceneBundle) -> np.ndarray:
    """Return Lab 5 home ``qpos`` with the cube at Box A."""
    qpos = pad_arm_qpos(bundle.mj_model, Q_HOME)
    qpos[BOX_QPOS_ADR : BOX_QPOS_ADR + 3] = LAB5_BOX_A_POS
    qpos[BOX_QPOS_ADR + 3 : BOX_QPOS_ADR + 7] = (1.0, 0.0, 0.0, 0.0)
    return qpos
