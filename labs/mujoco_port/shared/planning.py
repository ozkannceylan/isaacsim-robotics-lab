"""Lab 4 collision checking, RRT*, shortcutting, and quintic time parameterization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from shared.robotiq import (
    ACC_LIMITS,
    DT,
    NUM_ARM_JOINTS,
    Q_HOME,
    VELOCITY_LIMITS,
    pad_arm_qpos,
)
from shared.scenes import LAB4_OBSTACLE_SPECS, SceneBundle

PLANNER_STEP_SIZE = 0.16
PLANNER_GOAL_BIAS = 0.20
PLANNER_REWIRE_RADIUS = 0.90
PLANNER_GOAL_TOLERANCE = 0.10
PLANNER_MAX_ITER = 2000
PLANNER_SAMPLING_MARGIN = np.full(NUM_ARM_JOINTS, np.pi * 0.75)
PLANNER_SEED_BANK = (42, 17, 7, 100, 200, 333, 500)
SHORTCUT_ITER = 220
IK_ERROR_TOL = 2.0e-3
MIN_CLEARANCE_M = 0.03
VEL_SCALE = 0.18
ACC_SCALE = 0.14
JOINT_LOWER = np.full(NUM_ARM_JOINTS, -2.0 * math.pi)
JOINT_UPPER = np.full(NUM_ARM_JOINTS, 2.0 * math.pi)

SLALOM_WAYPOINTS = (
    np.array([0.32, -0.30, 0.56]),
    np.array([0.38, -0.28, 0.56]),
    np.array([0.45, 0.00, 0.56]),
    np.array([0.50, 0.22, 0.56]),
    np.array([0.55, 0.00, 0.56]),
    np.array([0.60, -0.22, 0.56]),
    np.array([0.65, 0.00, 0.56]),
    np.array([0.70, 0.22, 0.56]),
    np.array([0.76, 0.00, 0.56]),
)
SLALOM_LABELS = (
    "Start",
    "Left of Box 1",
    "Gap 1-2",
    "Right of Box 2",
    "Gap 2-3",
    "Left of Box 3",
    "Gap 3-4",
    "Right of Box 4",
    "Exit",
)


@dataclass(frozen=True)
class ObstacleSpec:
    """Axis-aligned obstacle box specification."""

    name: str
    position: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.85, 0.22, 0.22, 1.0)


OBSTACLES = tuple(
    ObstacleSpec(name, position, half_extents, rgba) for name, position, half_extents, rgba in LAB4_OBSTACLE_SPECS
)
TABLE_SPEC = ObstacleSpec("table", (0.45, 0.0, 0.30), (0.30, 0.40, 0.015), (0.55, 0.38, 0.20, 1.0))


class CollisionChecker:
    """MuJoCo-geometry collision checker on the executed UR5e + Robotiq scene."""

    def __init__(
        self,
        bundle: SceneBundle,
        self_collision: bool = True,
        adjacency_gap: int = 1,
        include_table: bool = True,
    ) -> None:
        self.bundle = bundle
        self.mj_model = bundle.mj_model
        self.mj_data = mujoco.MjData(self.mj_model)
        self.self_collision = bool(self_collision)
        self.adjacency_gap = int(adjacency_gap)
        self._body_names = [
            mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            for body_id in range(self.mj_model.nbody)
        ]
        obstacle_body_names = {spec.name for spec in OBSTACLES}
        if include_table:
            obstacle_body_names.add("table")
        self._environment_body_ids = {
            body_id for body_id, name in enumerate(self._body_names) if name in obstacle_body_names
        }
        self._robot_body_ids = {
            body_id
            for body_id, name in enumerate(self._body_names)
            if body_id != 0 and body_id not in self._environment_body_ids and name != "world"
        }
        self._robot_geom_ids = [
            geom_id
            for geom_id in range(self.mj_model.ngeom)
            if self.mj_model.geom_contype[geom_id] != 0
            and int(self.mj_model.geom_bodyid[geom_id]) in self._robot_body_ids
        ]
        self._environment_geom_ids = [
            geom_id
            for geom_id in range(self.mj_model.ngeom)
            if self.mj_model.geom_contype[geom_id] != 0
            and int(self.mj_model.geom_bodyid[geom_id]) in self._environment_body_ids
        ]
        self._table_geom_ids = [
            geom_id
            for geom_id in self._environment_geom_ids
            if self._body_names[int(self.mj_model.geom_bodyid[geom_id])] == "table"
        ]
        self._contact_pairs: set[tuple[int, int]] = set()
        self._obstacle_pairs: list[tuple[int, int]] = []
        self._table_pairs: list[tuple[int, int]] = []
        self._self_pairs: list[tuple[int, int]] = []
        for robot_gid in self._robot_geom_ids:
            for env_gid in self._environment_geom_ids:
                pair = (min(robot_gid, env_gid), max(robot_gid, env_gid))
                self._contact_pairs.add(pair)
                if env_gid in self._table_geom_ids:
                    self._table_pairs.append(pair)
                else:
                    self._obstacle_pairs.append(pair)
        if self.self_collision:
            for i, geom1 in enumerate(self._robot_geom_ids):
                for geom2 in self._robot_geom_ids[i + 1 :]:
                    if not self._is_self_pair_enabled(geom1, geom2):
                        continue
                    pair = (min(geom1, geom2), max(geom1, geom2))
                    self._contact_pairs.add(pair)
                    self._self_pairs.append(pair)

    def _body_tree_distance(self, body1: int, body2: int) -> int:
        ancestors: dict[int, int] = {}
        cur = body1
        dist = 0
        while True:
            ancestors[cur] = dist
            if cur == 0:
                break
            cur = int(self.mj_model.body_parentid[cur])
            dist += 1
        cur = body2
        dist = 0
        while True:
            if cur in ancestors:
                return ancestors[cur] + dist
            if cur == 0:
                return dist
            cur = int(self.mj_model.body_parentid[cur])
            dist += 1

    def _is_self_pair_enabled(self, geom1: int, geom2: int) -> bool:
        body1 = int(self.mj_model.geom_bodyid[geom1])
        body2 = int(self.mj_model.geom_bodyid[geom2])
        if body1 == body2:
            return False
        name1 = self._body_names[body1]
        name2 = self._body_names[body2]
        if name1.startswith("2f85_") and name2.startswith("2f85_"):
            return False
        return self._body_tree_distance(body1, body2) > self.adjacency_gap

    def _forward(self, q: np.ndarray) -> None:
        self.mj_data.qpos[:] = pad_arm_qpos(self.mj_model, q)
        self.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def is_collision_free(self, q: np.ndarray) -> bool:
        """Return True if ``q`` has no monitored contacts with ``dist <= 0``."""
        self._forward(q)
        for contact_id in range(int(self.mj_data.ncon)):
            contact = self.mj_data.contact[contact_id]
            if float(contact.dist) > 0.0:
                continue
            pair = (min(int(contact.geom1), int(contact.geom2)), max(int(contact.geom1), int(contact.geom2)))
            if pair in self._contact_pairs:
                return False
        return True

    def is_path_free(self, q1: np.ndarray, q2: np.ndarray, resolution: float = 0.05) -> bool:
        """Check a straight joint-space edge at the given resolution."""
        diff = np.asarray(q2, dtype=np.float64) - np.asarray(q1, dtype=np.float64)
        dist = float(np.linalg.norm(diff))
        if dist < 1e-9:
            return self.is_collision_free(q1)
        n_steps = max(2, int(np.ceil(dist / resolution)) + 1)
        for i in range(n_steps):
            if not self.is_collision_free(q1 + (i / (n_steps - 1)) * diff):
                return False
        return True

    def _min_distance_for_pairs(self, q: np.ndarray, pairs: list[tuple[int, int]]) -> float:
        self._forward(q)
        if not pairs:
            return float("inf")
        fromto = np.zeros(6, dtype=np.float64)
        min_distance = float("inf")
        for geom1, geom2 in pairs:
            distance = mujoco.mj_geomDistance(self.mj_model, self.mj_data, geom1, geom2, 10.0, fromto)
            min_distance = min(min_distance, float(distance))
        if abs(min_distance) < 1e-8:
            return 0.0
        return min_distance

    def compute_min_obstacle_distance(self, q: np.ndarray) -> float:
        """Minimum signed distance between robot geoms and the four slalom boxes."""
        return self._min_distance_for_pairs(q, self._obstacle_pairs)

    def compute_min_distance(self, q: np.ndarray) -> float:
        """Minimum signed distance over obstacle, table, and enabled self pairs."""
        return self._min_distance_for_pairs(q, self._obstacle_pairs + self._table_pairs + self._self_pairs)


class ClearanceAwareChecker:
    """Collision checker that also enforces ``MIN_CLEARANCE_M`` to the boxes."""

    def __init__(self, base: CollisionChecker, min_clearance: float = MIN_CLEARANCE_M) -> None:
        self.base = base
        self.min_clearance = float(min_clearance)

    def is_collision_free(self, q: np.ndarray) -> bool:
        return self.base.is_collision_free(q) and (
            self.base.compute_min_obstacle_distance(q) >= self.min_clearance
        )

    def is_path_free(self, q1: np.ndarray, q2: np.ndarray, resolution: float = 0.04) -> bool:
        diff = np.asarray(q2, dtype=np.float64) - np.asarray(q1, dtype=np.float64)
        dist = float(np.linalg.norm(diff))
        if dist < 1e-9:
            return self.is_collision_free(q1)
        n = max(2, int(np.ceil(dist / resolution)) + 1)
        for i in range(n):
            if not self.is_collision_free(q1 + (i / (n - 1)) * diff):
                return False
        return True


@dataclass
class RRTNode:
    """Node in the RRT search tree."""

    q: np.ndarray
    parent: int | None = None
    cost: float = 0.0


class RRTStarPlanner:
    """Joint-space RRT / RRT* planner."""

    def __init__(
        self,
        collision_checker: CollisionChecker | ClearanceAwareChecker,
        joint_limits_lower: np.ndarray | None = None,
        joint_limits_upper: np.ndarray | None = None,
        step_size: float = 0.3,
        goal_bias: float = 0.1,
        rewire_radius: float = 1.0,
        goal_tolerance: float = 0.15,
    ) -> None:
        self.cc = collision_checker
        self.lower = JOINT_LOWER if joint_limits_lower is None else np.asarray(joint_limits_lower, dtype=np.float64)
        self.upper = JOINT_UPPER if joint_limits_upper is None else np.asarray(joint_limits_upper, dtype=np.float64)
        self.step_size = float(step_size)
        self.goal_bias = float(goal_bias)
        self.rewire_radius = float(rewire_radius)
        self.goal_tolerance = float(goal_tolerance)
        self._tree: list[RRTNode] = []
        self._rng = np.random.default_rng()

    @property
    def tree(self) -> list[RRTNode]:
        return self._tree

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        max_iter: int = 5000,
        rrt_star: bool = True,
        seed: int | None = None,
    ) -> list[np.ndarray] | None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if not self.cc.is_collision_free(q_start) or not self.cc.is_collision_free(q_goal):
            return None
        self._tree = [RRTNode(q=np.asarray(q_start, dtype=np.float64).copy(), parent=None, cost=0.0)]
        goal_node_idx: int | None = None
        q_goal_arr = np.asarray(q_goal, dtype=np.float64)
        for _ in range(int(max_iter)):
            q_rand = self._sample(q_goal_arr)
            nearest_idx = self._nearest(q_rand)
            q_nearest = self._tree[nearest_idx].q
            q_new = self._steer(q_nearest, q_rand)
            if not self.cc.is_path_free(q_nearest, q_new):
                continue
            if rrt_star:
                new_idx = self._extend_rrt_star(q_new, nearest_idx)
            else:
                cost = self._tree[nearest_idx].cost + self._dist(q_nearest, q_new)
                self._tree.append(RRTNode(q=q_new, parent=nearest_idx, cost=cost))
                new_idx = len(self._tree) - 1
            if self._dist(q_new, q_goal_arr) < self.goal_tolerance and self.cc.is_path_free(q_new, q_goal_arr):
                cost_to_goal = self._tree[new_idx].cost + self._dist(q_new, q_goal_arr)
                if goal_node_idx is None or cost_to_goal < self._tree[goal_node_idx].cost:
                    if goal_node_idx is None:
                        self._tree.append(RRTNode(q=q_goal_arr.copy(), parent=new_idx, cost=cost_to_goal))
                        goal_node_idx = len(self._tree) - 1
                    else:
                        self._tree[goal_node_idx].parent = new_idx
                        self._tree[goal_node_idx].cost = cost_to_goal
                if not rrt_star and goal_node_idx is not None:
                    return self._extract_path(goal_node_idx)
        if goal_node_idx is not None:
            return self._extract_path(goal_node_idx)
        return None

    def _sample(self, q_goal: np.ndarray) -> np.ndarray:
        if self._rng.random() < self.goal_bias:
            return q_goal.copy()
        return self._rng.uniform(self.lower, self.upper)

    def _nearest(self, q: np.ndarray) -> int:
        dists = [self._dist(node.q, q) for node in self._tree]
        return int(np.argmin(dists))

    def _steer(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        diff = q_to - q_from
        dist = float(np.linalg.norm(diff))
        if dist <= self.step_size:
            return q_to.copy()
        return q_from + (diff / dist) * self.step_size

    def _dist(self, q1: np.ndarray, q2: np.ndarray) -> float:
        return float(np.linalg.norm(q1 - q2))

    def _near(self, q: np.ndarray) -> list[int]:
        return [i for i, node in enumerate(self._tree) if self._dist(node.q, q) <= self.rewire_radius]

    def _extend_rrt_star(self, q_new: np.ndarray, nearest_idx: int) -> int:
        near_indices = self._near(q_new)
        best_parent = nearest_idx
        best_cost = self._tree[nearest_idx].cost + self._dist(self._tree[nearest_idx].q, q_new)
        for idx in near_indices:
            candidate_cost = self._tree[idx].cost + self._dist(self._tree[idx].q, q_new)
            if candidate_cost < best_cost and self.cc.is_path_free(self._tree[idx].q, q_new):
                best_parent = idx
                best_cost = candidate_cost
        self._tree.append(RRTNode(q=q_new, parent=best_parent, cost=best_cost))
        new_idx = len(self._tree) - 1
        for idx in near_indices:
            if idx == best_parent:
                continue
            new_cost = best_cost + self._dist(q_new, self._tree[idx].q)
            if new_cost < self._tree[idx].cost and self.cc.is_path_free(q_new, self._tree[idx].q):
                self._tree[idx].parent = new_idx
                self._propagate_cost(idx, new_cost)
        return new_idx

    def _propagate_cost(self, idx: int, new_cost: float) -> None:
        self._tree[idx].cost = new_cost
        for i, node in enumerate(self._tree):
            if node.parent == idx:
                self._propagate_cost(i, new_cost + self._dist(self._tree[idx].q, node.q))

    def _extract_path(self, goal_idx: int) -> list[np.ndarray]:
        path: list[np.ndarray] = []
        idx: int | None = goal_idx
        while idx is not None:
            path.append(self._tree[idx].q.copy())
            idx = self._tree[idx].parent
        path.reverse()
        return path


def shortcut_path(
    path: list[np.ndarray],
    collision_checker: CollisionChecker | ClearanceAwareChecker,
    max_iter: int = 200,
    seed: int | None = None,
) -> list[np.ndarray]:
    """Shorten a C-space path by collision-free shortcuts."""
    if len(path) <= 2:
        return [q.copy() for q in path]
    rng = np.random.default_rng(seed)
    result = [q.copy() for q in path]
    for _ in range(int(max_iter)):
        if len(result) <= 2:
            break
        i = int(rng.integers(0, len(result) - 2))
        j = int(rng.integers(i + 2, len(result)))
        if collision_checker.is_path_free(result[i], result[j]):
            result = result[: i + 1] + result[j:]
    return result


def densify_path(path: list[np.ndarray], max_step: float = 0.05) -> list[np.ndarray]:
    """Insert intermediate configs so consecutive points are ``<= max_step`` apart."""
    dense: list[np.ndarray] = [path[0].copy()]
    for i in range(len(path) - 1):
        diff = path[i + 1] - path[i]
        dist = float(np.linalg.norm(diff))
        if dist <= max_step:
            dense.append(path[i + 1].copy())
            continue
        n_steps = max(2, int(np.ceil(dist / max_step)))
        for j in range(1, n_steps + 1):
            dense.append(path[i] + (j / n_steps) * diff)
    return dense


def _filter_duplicate_waypoints(path: list[np.ndarray]) -> np.ndarray:
    waypoints = np.array(path, dtype=np.float64)
    filtered = [waypoints[0]]
    for i in range(1, len(waypoints)):
        if float(np.linalg.norm(waypoints[i] - filtered[-1])) > 1e-8:
            filtered.append(waypoints[i])
    return np.array(filtered, dtype=np.float64)


def parameterize_quintic(
    path: list[np.ndarray],
    vel_limits: np.ndarray,
    acc_limits: np.ndarray,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Conservative quintic timing used because TOPP-RA has no Windows cp312 wheel."""
    waypoints = _filter_duplicate_waypoints(path)
    dof = waypoints.shape[1]
    if len(waypoints) < 2:
        times = np.array([0.0])
        zeros = np.zeros((1, dof))
        return times, waypoints[:1], zeros, zeros
    all_t: list[np.ndarray] = []
    all_q: list[np.ndarray] = []
    all_qd: list[np.ndarray] = []
    all_qdd: list[np.ndarray] = []
    t_offset = 0.0
    vel_scale = 1.90
    acc_scale = 6.0
    for seg_idx in range(len(waypoints) - 1):
        q0 = waypoints[seg_idx]
        q1 = waypoints[seg_idx + 1]
        delta = q1 - q0
        t_vel = vel_scale * float(np.max(np.abs(delta) / np.maximum(vel_limits, 1e-8)))
        t_acc = math.sqrt(acc_scale * float(np.max(np.abs(delta) / np.maximum(acc_limits, 1e-8))))
        duration = max(t_vel, t_acc, 5.0 * dt)
        n_steps = max(2, int(np.ceil(duration / dt)) + 1)
        u = np.linspace(0.0, 1.0, n_steps)
        if seg_idx < len(waypoints) - 2:
            u = u[:-1]
        s = 10 * u**3 - 15 * u**4 + 6 * u**5
        ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / duration
        dds = (60 * u - 180 * u**2 + 120 * u**3) / (duration**2)
        all_t.append(t_offset + u * duration)
        all_q.append(q0[np.newaxis, :] + s[:, np.newaxis] * delta[np.newaxis, :])
        all_qd.append(ds[:, np.newaxis] * delta[np.newaxis, :])
        all_qdd.append(dds[:, np.newaxis] * delta[np.newaxis, :])
        t_offset += duration
    return np.concatenate(all_t), np.vstack(all_q), np.vstack(all_qd), np.vstack(all_qdd)


def parameterize_topp_ra(
    path: list[np.ndarray],
    vel_limits: np.ndarray,
    acc_limits: np.ndarray,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep the Lab 4 public API and use the quintic fallback (no ``toppra``)."""
    return parameterize_quintic(path, vel_limits, acc_limits, dt)


def build_ik_seed_bank() -> list[np.ndarray]:
    """Fixed 23-seed bank used by the Lab 4 slalom IK."""
    seeds = [Q_HOME.copy()]
    for base_delta in np.linspace(-3.0, 2.0, 11):
        shoulder_seed = Q_HOME.copy()
        shoulder_seed[0] += base_delta
        shoulder_seed[1] += 0.6
        shoulder_seed[2] -= 0.4
        seeds.append(shoulder_seed)
        elbow_seed = Q_HOME.copy()
        elbow_seed[0] += base_delta
        elbow_seed[1] += 0.2
        elbow_seed[2] -= 0.8
        seeds.append(elbow_seed)
    return seeds


def scaled_limits() -> tuple[np.ndarray, np.ndarray]:
    """Return Lab 4 velocity and acceleration limits after the slalom scales."""
    return VEL_SCALE * VELOCITY_LIMITS, ACC_SCALE * ACC_LIMITS
