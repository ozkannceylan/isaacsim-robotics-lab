"""Lab 4 port: collision-free slalom around four staggered obstacle boxes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from capture import maybe_create_recorder
from kinematics import Q_HOME, fk_tool0, gravity_torque, pd_gravity_torque, solve_ik
from runtime import MODELS_DIR, MujocoCpuBackend, make_backend, resolve_backend, resolve_device, write_metrics

# 0.46 m keeps the forearm above the 0.315 m table at the far waypoints.
# A 0.42 m weave is reachable, but table-free IK disappears on the last north knots.
SLALOM_Z = 0.46
# Axis-aligned weave: translate in X on the open side of each box, then cross Y
# in the gap. Straight Cartesian chords clip the boxes, so segments are joined
# in joint space with a collision-checked RRT connector when needed.
SLALOM_WAYPOINTS = np.array(
    [
        [0.32, -0.32, SLALOM_Z],
        [0.46, -0.32, SLALOM_Z],
        [0.46, 0.00, SLALOM_Z],
        [0.46, 0.32, SLALOM_Z],
        [0.54, 0.32, SLALOM_Z],
        [0.54, 0.00, SLALOM_Z],
        [0.54, -0.32, SLALOM_Z],
        [0.63, -0.32, SLALOM_Z],
        [0.63, 0.00, SLALOM_Z],
        [0.63, 0.32, SLALOM_Z],
        [0.65, 0.32, SLALOM_Z],
        # Lift before the far reach: the low branch cannot continue past x=0.65
        # without a table or obstacle collision, and the free branch is disconnected.
        [0.65, 0.32, 0.58],
        [0.72, 0.32, 0.58],
    ],
    dtype=np.float64,
)
KP = np.array([700.0, 700.0, 600.0, 180.0, 180.0, 120.0], dtype=np.float64)
KD = np.array([40.0, 40.0, 35.0, 10.0, 10.0, 8.0], dtype=np.float64)
MIN_PLAN_CLEARANCE_M = 0.012


def _cosine_blend(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Cosine-interpolated samples from ``a`` to ``b``."""
    if n <= 1:
        return np.asarray(b, dtype=np.float64).reshape(1, -1)
    u = np.linspace(0.0, 1.0, n)
    s = 0.5 - 0.5 * np.cos(np.pi * u)
    a_arr = np.asarray(a, dtype=np.float64).reshape(1, -1)
    b_arr = np.asarray(b, dtype=np.float64).reshape(1, -1)
    return (1.0 - s)[:, None] * a_arr + s[:, None] * b_arr


def _ik_seeds(q_prev: np.ndarray) -> list[np.ndarray]:
    """Build a deterministic seed bank around the previous solution."""
    q_prev = np.asarray(q_prev, dtype=np.float64).reshape(6)
    seeds = [q_prev.copy(), Q_HOME.copy()]
    seeds.append(q_prev + np.array([0.20, 0.0, 0.0, 0.0, 0.0, 0.0]))
    seeds.append(q_prev + np.array([-0.20, 0.0, 0.0, 0.0, 0.0, 0.0]))
    families = (
        (-1.6, 1.8, -1.8, -1.57),
        (-1.2, 1.5, -1.9, -1.57),
        (-0.9, 1.2, -2.1, -1.57),
        (-1.4, 1.7, -1.4, 1.57),
        (-0.7, 1.0, -1.6, 1.57),
        (-1.8, 2.0, -1.2, -1.2),
        (-1.1, 1.6, -0.8, -1.57),
        (-2.0, 1.4, -1.0, 1.2),
        (-0.5, 0.8, -1.8, -1.57),
        (-1.3, 2.2, -2.0, 0.8),
        (-1.0, 1.9, -2.4, -1.57),
        (-1.7, 1.3, -0.6, 1.57),
        (-0.8, 1.6, -2.2, -1.57),
        (-1.0, 2.0, -2.4, 1.57),
        (-0.4, 1.2, -1.8, -1.57),
        (-1.5, 2.2, -1.0, 0.0),
        (-2.0, 1.0, -0.5, 1.57),
        (0.2, 1.4, -2.0, -1.57),
    )
    for pan in np.linspace(-0.2, 1.9, 10):
        for lift, elbow, wrist_1, wrist_2 in families:
            seeds.append(np.array([pan, lift, elbow, wrist_1, wrist_2, 0.0], dtype=np.float64))
    return seeds


class _ClearanceChecker:
    """CPU MuJoCo helper that scores whole-arm obstacle clearance."""

    def __init__(self) -> None:
        self.backend = MujocoCpuBackend(
            MODELS_DIR / "scene_obstacles.xml", num_envs=1, add_ground=True
        )

    def measure(self, q: np.ndarray) -> tuple[float, int]:
        """Return ``(min_clearance_m, obstacle_contact_count)`` at ``q``."""
        import mujoco

        self.backend.datas[0].qpos[:6] = np.asarray(q, dtype=np.float64)
        self.backend.datas[0].qvel[:6] = 0.0
        mujoco.mj_forward(self.backend.model, self.backend.datas[0])
        return self.backend.min_obstacle_clearance(), self.backend.obstacle_contact_count()

    def configuration_free(self, q: np.ndarray, min_clearance: float) -> bool:
        """Return True if ``q`` clears obstacles, the table, the floor, and itself."""
        import mujoco

        clearance, contacts = self.measure(q)
        if contacts > 0 or clearance < min_clearance:
            return False
        model = self.backend.model
        data = self.backend.datas[0]
        robot = set(self.backend._robot_geom_ids)
        table_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"))
        floor_ids = {
            gid
            for gid in range(model.ngeom)
            if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        }
        for i in range(int(data.ncon)):
            g1 = int(data.contact[i].geom1)
            g2 = int(data.contact[i].geom2)
            pair = {g1, g2}
            if pair & robot and (table_id in pair or pair & floor_ids):
                return False
            if g1 in robot and g2 in robot:
                return False
        return True


def _solve_clear_ik(
    checker: _ClearanceChecker,
    target: np.ndarray,
    q_prev: np.ndarray,
    min_clearance: float = MIN_PLAN_CLEARANCE_M,
) -> tuple[np.ndarray, float]:
    """Find a collision-free IK solution, preferring clearance and continuity."""
    candidates: list[tuple[float, float, np.ndarray]] = []
    for seed in _ik_seeds(q_prev):
        q_sol, ok, _err = solve_ik(
            target, q_init=seed, rot_des=None, max_iter=55, tol=1.5e-3
        )
        if not ok:
            continue
        clearance, _contacts = checker.measure(q_sol)
        if checker.configuration_free(q_sol, min_clearance):
            jump = float(np.linalg.norm(q_sol - q_prev))
            candidates.append((clearance, jump, q_sol.copy()))
    if not candidates:
        raise RuntimeError(f"No collision-free IK for slalom target {target}")
    # Prefer continuity so consecutive knots stay in the same IK branch.
    candidates.sort(key=lambda item: (item[1], -item[0]))
    chosen = candidates[0]
    return chosen[2], chosen[0]


def _edge_clear(
    checker: _ClearanceChecker,
    q_a: np.ndarray,
    q_b: np.ndarray,
    resolution: float = 0.06,
    min_clearance: float = 0.008,
) -> bool:
    """Return True if the straight joint-space edge stays clear."""
    delta = np.asarray(q_b, dtype=np.float64) - np.asarray(q_a, dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    count = max(2, int(np.ceil(dist / resolution)) + 1)
    for i in range(count):
        q = np.asarray(q_a, dtype=np.float64) + (i / (count - 1)) * delta
        if not checker.configuration_free(q, min_clearance):
            return False
    return True


def _rrt_connect(
    checker: _ClearanceChecker,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    seed: int = 7,
    max_iter: int = 4000,
    step: float = 0.30,
) -> list[np.ndarray]:
    """Bidirectional RRT in joint space between two collision-free configs."""
    rng = np.random.default_rng(seed)
    tree_a = [np.asarray(q_start, dtype=np.float64).copy()]
    parent_a = [-1]
    tree_b = [np.asarray(q_goal, dtype=np.float64).copy()]
    parent_b = [-1]

    def nearest(tree: list[np.ndarray], q: np.ndarray) -> int:
        """Index of the closest tree node."""
        dists = [float(np.linalg.norm(node - q)) for node in tree]
        return int(np.argmin(dists))

    def extend(tree: list[np.ndarray], parent: list[int], target: np.ndarray) -> int | None:
        """Take one collision-checked step toward ``target``."""
        idx = nearest(tree, target)
        diff = target - tree[idx]
        dist = float(np.linalg.norm(diff))
        q_new = target.copy() if dist <= step else tree[idx] + diff / dist * step
        if not _edge_clear(checker, tree[idx], q_new):
            return None
        tree.append(q_new)
        parent.append(idx)
        return len(tree) - 1

    def trace(tree: list[np.ndarray], parent: list[int], idx: int) -> list[np.ndarray]:
        """Follow parent links back to the root."""
        path = []
        while idx >= 0:
            path.append(tree[idx])
            idx = parent[idx]
        path.reverse()
        return path

    for iteration in range(max_iter):
        if rng.random() < 0.25:
            sample = tree_b[0] if iteration % 2 == 0 else tree_a[0]
        else:
            sample = rng.uniform(-np.pi, np.pi, size=6)
        idx_a = extend(tree_a, parent_a, sample)
        if idx_a is None:
            continue
        idx_b = extend(tree_b, parent_b, tree_a[idx_a])
        if idx_b is None:
            continue
        if _edge_clear(checker, tree_a[idx_a], tree_b[idx_b]) and float(
            np.linalg.norm(tree_a[idx_a] - tree_b[idx_b])
        ) <= step * 1.6:
            path = trace(tree_a, parent_a, idx_a) + trace(tree_b, parent_b, idx_b)[::-1]
            return path
    raise RuntimeError("RRT failed to connect slalom knots")


def _shortcut_path(
    checker: _ClearanceChecker,
    path: list[np.ndarray],
    iterations: int = 60,
    seed: int = 11,
) -> list[np.ndarray]:
    """Replace collision-free subpaths with direct joint-space edges."""
    rng = np.random.default_rng(seed)
    nodes = [np.asarray(q, dtype=np.float64).copy() for q in path]
    if len(nodes) < 3:
        return nodes
    for _ in range(iterations):
        if len(nodes) < 3:
            break
        i = int(rng.integers(0, len(nodes) - 2))
        j = int(rng.integers(i + 2, len(nodes)))
        if _edge_clear(checker, nodes[i], nodes[j]):
            nodes = nodes[: i + 1] + nodes[j:]
    return nodes


def _sample_timed_trajectory(
    q_traj: np.ndarray,
    speed_rad_s: float,
    dt: float,
) -> np.ndarray:
    """Resample a joint polyline at a constant joint-space speed."""
    deltas = np.linalg.norm(np.diff(q_traj, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(deltas)])
    duration = float(arc[-1] / max(speed_rad_s, 1e-6))
    count = int(np.ceil(duration / dt)) + 1
    samples = np.zeros((count, q_traj.shape[1]), dtype=np.float64)
    for i in range(count):
        travel = min(i * dt * speed_rad_s, float(arc[-1]))
        idx = int(np.searchsorted(arc, travel, side="right") - 1)
        idx = min(max(idx, 0), len(q_traj) - 2)
        span = max(float(arc[idx + 1] - arc[idx]), 1e-9)
        blend = (travel - float(arc[idx])) / span
        samples[i] = (1.0 - blend) * q_traj[idx] + blend * q_traj[idx + 1]
    return samples


def _densify_joint_path(path: list[np.ndarray], max_step: float = 0.035) -> np.ndarray:
    """Insert joint samples so consecutive configurations stay close."""
    samples = [np.asarray(path[0], dtype=np.float64).copy()]
    for q_a, q_b in zip(path[:-1], path[1:]):
        dist = float(np.linalg.norm(q_b - q_a))
        count = max(1, int(np.ceil(dist / max_step)))
        for i in range(1, count + 1):
            samples.append((1.0 - i / count) * q_a + (i / count) * q_b)
    return np.stack(samples, axis=0)


def plan_slalom_trajectory(
    samples_per_segment: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded DLS-IK through slalom via-points with whole-arm clearance checks.

    Planning uses a CPU MuJoCo scene so collision checks stay available even
    when the execution backend is Newton. ``samples_per_segment`` is kept for
    API stability; the executed path is densified in joint space.

    Returns:
        Joint trajectory ``(T, 6)`` and Cartesian via-points ``(K, 3)``.
    """
    del samples_per_segment
    checker = _ClearanceChecker()
    q_prev = Q_HOME.copy()
    q_knots: list[np.ndarray] = []
    for target in SLALOM_WAYPOINTS:
        q_sol, _clear = _solve_clear_ik(checker, target, q_prev)
        q_prev = q_sol
        q_knots.append(q_sol.copy())

    joint_path = [q_knots[0].copy()]
    for seg_i, (q_a, q_b) in enumerate(zip(q_knots[:-1], q_knots[1:])):
        if _edge_clear(checker, q_a, q_b):
            segment = [q_a, q_b]
        else:
            segment = _rrt_connect(checker, q_a, q_b, seed=7 + seg_i)
        segment = _shortcut_path(checker, segment, seed=11 + seg_i)
        joint_path.extend(segment[1:])

    traj = _densify_joint_path(joint_path)
    if not _path_clear(checker, traj, min_clearance=0.008):
        raise RuntimeError("Planned slalom path is not collision-free")
    return traj, SLALOM_WAYPOINTS.copy()


def _path_clear(
    checker: _ClearanceChecker,
    traj: np.ndarray,
    min_clearance: float,
) -> bool:
    """Return True if every sample stays above ``min_clearance``."""
    for q in traj:
        if not checker.configuration_free(q, min_clearance):
            return False
    return True


def run_obstacle_slalom(
    backend: str = "auto",
    device: str = "auto",
    num_envs: int = 1,
    steps: int | None = None,
    record_dir: Path | None = None,
    width: int = 960,
    height: int = 540,
    fps: int = 30,
    metrics_out: Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Plan and execute the obstacle slalom, reporting clearance and tracking."""
    resolved_backend = resolve_backend(backend)
    resolved_device = resolve_device(device)
    q_traj, waypoints = plan_slalom_trajectory()
    sim = make_backend(
        MODELS_DIR / "scene_obstacles.xml",
        backend=backend,
        device=device,
        num_envs=num_envs,
        add_ground=True,
    )
    # Time-parameterize at a modest joint speed so PD tracking stays unsaturated.
    q_exec = _sample_timed_trajectory(q_traj, speed_rad_s=0.55, dt=sim.dt)
    if steps is not None:
        if steps < len(q_exec):
            idx = np.linspace(0, len(q_exec) - 1, steps).astype(int)
            q_exec = q_exec[idx]
        elif steps > len(q_exec):
            pad = np.repeat(q_exec[-1:], steps - len(q_exec), axis=0)
            q_exec = np.concatenate([q_exec, pad], axis=0)
    q0 = np.repeat(q_exec[0].reshape(1, 6), num_envs, axis=0)
    sim.reset(q0)
    for _ in range(120):
        sim.step(pd_gravity_torque(sim.get_q(), sim.get_qd(), q0, KP, KD))

    recorder = maybe_create_recorder(
        record_dir,
        width=width,
        height=height,
        fps=fps,
        title="UR5e obstacle slalom",
        backend=sim.name,
        device=resolved_device,
        num_envs=num_envs,
        overwrite=overwrite,
    )
    record_every = max(int(round(1.0 / (fps * sim.dt))), 1)

    contact_count = 0
    table_contacts = 0
    floor_contacts = 0
    min_clear = float("inf")
    track_err = []
    t0 = time.perf_counter()
    for step, q_des in enumerate(q_exec):
        q = sim.get_q()
        qd = sim.get_qd()
        q_des_batch = np.repeat(q_des.reshape(1, 6), num_envs, axis=0)
        nxt = q_exec[min(step + 1, len(q_exec) - 1)]
        qd_des = (nxt - q_des) / sim.dt
        tau = KP * (q_des_batch - q) + KD * (qd_des - qd) + gravity_torque(q)
        tau = np.clip(tau, -180.0, 180.0)
        sim.step(tau)
        contact_count += sim.obstacle_contact_count()
        support = sim.support_contact_counts()
        table_contacts += int(support["table"])
        floor_contacts += int(support["floor"])
        clearance = sim.min_obstacle_clearance()
        if not np.isfinite(clearance):
            raise RuntimeError("Obstacle clearance is not finite")
        min_clear = min(min_clear, clearance)
        track_err.append(sim.get_q() - q_des_batch)
        if recorder is not None and step % record_every == 0:
            handles = sim.newton_handles()
            if handles is not None:
                model, _solver, state = handles
                recorder.capture(
                    model,
                    state,
                    sim_time=step * sim.dt,
                    metric_label="clearance_m",
                    metric_value=f"{min_clear:.3f}",
                    target_point=waypoints[
                        min(step * len(waypoints) // max(len(q_exec), 1), len(waypoints) - 1)
                    ],
                )
    elapsed = time.perf_counter() - t0
    if recorder is not None:
        recorder.close()

    err = np.asarray(track_err, dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.square(err))))
    metrics = {
        "backend": sim.name,
        "device": resolved_device,
        "num_envs": int(num_envs),
        "steps": int(len(q_exec)),
        "min_obstacle_clearance_m": float(min_clear),
        "obstacle_contact_count": int(contact_count),
        "table_contact_count": int(table_contacts),
        "floor_contact_count": int(floor_contacts),
        "joint_tracking_rms_rad": rms,
        "elapsed_s": elapsed,
        "waypoints": waypoints.tolist(),
        "ee_start": fk_tool0(q_traj[0])[0].tolist(),
        "ee_end": fk_tool0(q_traj[-1])[0].tolist(),
    }
    write_metrics(metrics, metrics_out)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the obstacle-slalom demo."""
    parser = argparse.ArgumentParser(description="UR5e collision-free obstacle slalom")
    parser.add_argument("--backend", default="auto", choices=("auto", "newton", "mujoco"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true", help="Skip ViewerGL capture.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing frame PNGs.")
    return parser


def main(argv: list[str] | None = None) -> dict:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    record_dir = None if args.no_render else args.record_dir
    return run_obstacle_slalom(
        backend=args.backend,
        device=args.device,
        num_envs=args.num_envs,
        steps=args.steps,
        record_dir=record_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        metrics_out=args.metrics_out,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
