"""Lab 2: Menagerie UR5e 3D cube draw with CTRL_DIRECT position servos."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.analytical import AnalyticalModel  # noqa: E402
from shared.runtime import CpuMuJoCoSim, NewtonSim, require_cuda  # noqa: E402
from shared.scenes import SceneBundle, build_ur5e_scene, menagerie_available  # noqa: E402
from shared.trajectory import quintic_profile, sample_times  # noqa: E402

Q_HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
CUBE_CENTER = np.array([0.30, 0.20, 0.55], dtype=np.float64)
CUBE_SIDE = 0.10
SEGMENT_DURATION = 1.0
SITE_NAME = "attachment_site"
KP = np.array([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0], dtype=np.float64)
KD = np.array([400.0, 400.0, 400.0, 100.0, 100.0, 100.0], dtype=np.float64)
SPACING = (1.4, 1.4, 0.0)
RMS_GATE_N1_M = 5.0e-4
RMS_GATE_N16_M = 2.0e-3
PEAK_TORQUE_GATE = 25.0


def cube_vertices(center: np.ndarray = CUBE_CENTER, side: float = CUBE_SIDE) -> np.ndarray:
    """Return the 8 cube vertices, shape ``(8, 3)``."""
    half = 0.5 * float(side)
    offsets = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=np.float64,
    )
    return offsets + np.asarray(center, dtype=np.float64).reshape(1, 3)


def cube_edges() -> tuple[tuple[int, int], ...]:
    """Return the 12 cube edges."""
    return (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )


# Closed walk. Eight odd-degree vertices force three retraced edges.
# Returning to vertex 0 keeps a phase wrap continuous.
CUBE_EDGE_WALK = (0, 1, 2, 3, 0, 4, 5, 6, 7, 4, 5, 1, 2, 6, 7, 3, 0)


def cube_path() -> list[int]:
    """Return a closed vertex walk that covers every cube edge."""
    return list(CUBE_EDGE_WALK)


def _rotation_error(rot_des: np.ndarray, rot_cur: np.ndarray) -> np.ndarray:
    """World-frame orientation error as a rotation vector."""
    rot_err = np.asarray(rot_des) @ np.asarray(rot_cur).T
    skew = np.array(
        [rot_err[2, 1] - rot_err[1, 2], rot_err[0, 2] - rot_err[2, 0], rot_err[1, 0] - rot_err[0, 1]],
        dtype=np.float64,
    )
    return 0.5 * skew


def solve_ik(
    analytical: AnalyticalModel,
    target: np.ndarray,
    rot_des: np.ndarray,
    q_init: np.ndarray,
    max_iter: int = 40,
    tol: float = 1.0e-5,
) -> np.ndarray:
    """Damped least-squares IK on ``attachment_site``."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    for _ in range(max_iter):
        pos, rot = analytical.fk_site(q, SITE_NAME)
        pos_err = np.asarray(target, dtype=np.float64) - pos
        ori_err = _rotation_error(rot_des, rot)
        if float(np.linalg.norm(pos_err)) < tol and float(np.linalg.norm(ori_err)) < 5e-3:
            return q
        jac = analytical.site_jacobian(q, SITE_NAME)
        err = np.concatenate([pos_err, ori_err])
        damping = 1.0e-3
        jj = jac @ jac.T + damping * np.eye(6)
        dq = jac.T @ np.linalg.solve(jj, err)
        q = q + np.clip(dq, -0.2, 0.2)
    pos, _rot = analytical.fk_site(q, SITE_NAME)
    if float(np.linalg.norm(np.asarray(target) - pos)) > 5.0e-4:
        raise RuntimeError(f"IK failed for target {np.asarray(target).tolist()}")
    return q


def build_cube_trajectory(analytical: AnalyticalModel, dt: float) -> dict[str, np.ndarray]:
    """Quintic Cartesian cube edges with continuous IK."""
    verts = cube_vertices()
    path = cube_path()
    _pos, rot_des = analytical.fk_site(Q_HOME, SITE_NAME)
    times: list[float] = []
    xyz: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    q_prev = solve_ik(analytical, verts[path[0]], rot_des, Q_HOME, max_iter=80)
    local = sample_times(SEGMENT_DURATION, dt)
    t_offset = 0.0
    for seg in range(len(path) - 1):
        p0 = verts[path[seg]]
        p1 = verts[path[seg + 1]]
        samples = local if seg == 0 else local[1:]
        for t_local in samples:
            x, _, _ = quintic_profile(p0[0], p1[0], SEGMENT_DURATION, float(t_local))
            y, _, _ = quintic_profile(p0[1], p1[1], SEGMENT_DURATION, float(t_local))
            z, _, _ = quintic_profile(p0[2], p1[2], SEGMENT_DURATION, float(t_local))
            target = np.array([float(x), float(y), float(z)], dtype=np.float64)
            q_prev = solve_ik(analytical, target, rot_des, q_prev)
            times.append(t_offset + float(t_local))
            xyz.append(target)
            q_list.append(q_prev.copy())
        t_offset += SEGMENT_DURATION
    q_arr = np.stack(q_list, axis=0)
    qd_arr = np.gradient(q_arr, dt, axis=0)
    return {
        "t": np.asarray(times, dtype=np.float64),
        "xyz": np.stack(xyz, axis=0),
        "q": q_arr,
        "qd": qd_arr,
        "vertices": verts,
        "rot_des": rot_des,
    }


class CpuBatchSim:
    """Independent MuJoCo CPU worlds used when CUDA is not requested."""

    def __init__(self, bundle: SceneBundle, num_envs: int) -> None:
        self.bundle = bundle
        self.sims = [CpuMuJoCoSim(bundle) for _ in range(int(num_envs))]
        self.num_envs = int(num_envs)
        self.solver_mode = "mujoco_cpu"
        self.dt = float(bundle.mj_model.opt.timestep)
        self.overflow_count = 0

    def reset(self, qpos: np.ndarray) -> None:
        q_arr = np.asarray(qpos, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = np.repeat(q_arr.reshape(1, -1), self.num_envs, axis=0)
        for i, sim in enumerate(self.sims):
            sim.reset(q_arr[i])
        self._refresh()

    def step(self, ctrl: np.ndarray) -> None:
        ctrl_arr = np.asarray(ctrl, dtype=np.float64)
        if ctrl_arr.ndim == 1:
            ctrl_arr = np.repeat(ctrl_arr.reshape(1, -1), self.num_envs, axis=0)
        for i, sim in enumerate(self.sims):
            sim.step(ctrl_arr[i])
        self._refresh()

    def get_qpos(self) -> np.ndarray:
        return np.stack([sim.get_qpos() for sim in self.sims], axis=0)

    def get_qvel(self) -> np.ndarray:
        return np.stack([sim.get_qvel() for sim in self.sims], axis=0)

    def actuator_force(self) -> np.ndarray:
        return np.stack([sim.data.qfrc_actuator.copy() for sim in self.sims], axis=0)

    def ncon(self) -> int:
        return int(max(sim.data.ncon for sim in self.sims))

    def metrics(self) -> dict[str, Any]:
        return {
            "solver_mode": self.solver_mode,
            "overflow_count": int(self.overflow_count),
            "ncon": self.ncon(),
            "backend_env": "cpu",
            "device_name": "cpu",
        }

    def _refresh(self) -> None:
        self.overflow_count = int(sum(sim.overflow_count for sim in self.sims))


class NewtonBatchSim:
    """Newton CUDA batch runtime with world replication and CTRL_DIRECT."""

    def __init__(self, bundle: SceneBundle, num_envs: int, device: str = "cuda") -> None:
        requested = device.lower()
        if requested != "cuda":
            raise ValueError("NewtonBatchSim is CUDA-only; Newton CPU is single-world")
        require_cuda()
        import newton
        from newton.solvers import SolverMuJoCo

        xml_text = bundle.xml_path.read_text(encoding="utf-8")
        robot = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(robot)
        robot.default_shape_cfg.gap = 0.0
        robot.add_mjcf(
            xml_text,
            parse_meshes=True,
            parse_visuals=True,
            visual_classes=bundle.visual_classes or ("visual",),
            collider_classes=bundle.collider_classes or ("collision", "eef_collision"),
            force_show_colliders=False,
            ctrl_direct=True,
            enable_self_collisions=True,
        )
        scene = newton.ModelBuilder()
        if int(num_envs) <= 1:
            scene.add_world(robot)
        else:
            scene.replicate(robot, copy_count=int(num_envs), spacing=SPACING)
        self.newton_model = scene.finalize(device="cuda")
        nconmax = max(int(bundle.nconmax) * int(num_envs), 128)
        njmax = max(int(bundle.njmax) * int(num_envs), 256)
        self.solver = SolverMuJoCo(
            self.newton_model,
            use_mujoco_cpu=False,
            use_mujoco_contacts=True,
            include_sites=True,
            skip_visual_only_geoms=True,
            njmax=njmax,
            nconmax=nconmax,
        )
        if bool(getattr(self.solver, "use_mujoco_cpu", False)):
            raise RuntimeError("CUDA run built a CPU MuJoCo solver")
        self.bundle = bundle
        self.num_envs = int(num_envs)
        self.solver_mode = "mujoco_warp"
        self.njmax = njmax
        self.nconmax = nconmax
        self.overflow_count = 0
        self.state_0 = self.newton_model.state()
        self.state_1 = self.newton_model.state()
        self.control = self.newton_model.control()
        self.contacts = None
        self.dt = float(bundle.mj_model.opt.timestep)
        mj_model = getattr(self.solver, "mj_model", None)
        if mj_model is not None:
            mj_model.geom_gap[:] = 0.0
        self.reset(np.repeat(bundle.mj_model.qpos0.reshape(1, -1), self.num_envs, axis=0))

    def reset(self, qpos: np.ndarray) -> None:
        q_arr = np.asarray(qpos, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = np.repeat(q_arr.reshape(1, -1), self.num_envs, axis=0)
        import newton

        self.state_0.joint_q.assign(q_arr.astype(np.float32).reshape(-1))
        self.state_0.joint_qd.assign(np.zeros(self.num_envs * self.bundle.mj_model.nv, dtype=np.float32))
        newton.eval_fk(self.newton_model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, 0.0)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._refresh_overflow()

    def write_ctrl(self, ctrl: np.ndarray) -> None:
        field = getattr(getattr(self.control, "mujoco", None), "ctrl", None)
        if field is None or not hasattr(field, "assign"):
            raise RuntimeError("Newton control.mujoco.ctrl is missing; CTRL_DIRECT path unavailable")
        ctrl_arr = np.asarray(ctrl, dtype=np.float32)
        if ctrl_arr.ndim == 1:
            ctrl_arr = np.repeat(ctrl_arr.reshape(1, -1), self.num_envs, axis=0)
        field.assign(ctrl_arr.reshape(-1))

    def solver_step(self) -> None:
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._refresh_overflow()

    def step(self, ctrl: np.ndarray | None = None) -> None:
        if ctrl is not None:
            self.write_ctrl(ctrl)
        self.solver_step()

    def get_qpos(self) -> np.ndarray:
        raw = np.asarray(self.state_0.joint_q.numpy(), dtype=np.float64).reshape(self.num_envs, -1)
        return raw[:, : self.bundle.mj_model.nq]

    def get_qvel(self) -> np.ndarray:
        raw = np.asarray(self.state_0.joint_qd.numpy(), dtype=np.float64).reshape(self.num_envs, -1)
        return raw[:, : self.bundle.mj_model.nv]

    def actuator_force(self) -> np.ndarray:
        """Return per-env actuator generalized forces, shape ``(num_envs, nv)``."""
        nv = int(self.bundle.mj_model.nv)
        mjw_data = getattr(self.solver, "mjw_data", None)
        qfrc = getattr(mjw_data, "qfrc_actuator", None) if mjw_data is not None else None
        if qfrc is not None and hasattr(qfrc, "numpy"):
            arr = np.asarray(qfrc.numpy(), dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(self.num_envs, -1)
            return arr.reshape(self.num_envs, -1)[:, :nv]
        forces = []
        mj_model = self.solver.mj_model
        mj_data = self.solver.mj_data
        import mujoco_warp

        for world in range(self.num_envs):
            mujoco_warp.get_data_into(mj_data, mj_model, self.solver.mjw_data, world_id=world)
            forces.append(np.asarray(mj_data.qfrc_actuator, dtype=np.float64).copy())
        return np.stack(forces, axis=0)

    def gpu_ncon(self) -> int:
        mjw_data = getattr(self.solver, "mjw_data", None)
        if mjw_data is None:
            raise RuntimeError("GPU solver is missing mjw_data")
        attr = getattr(mjw_data, "ncon", None)
        if attr is None:
            attr = getattr(mjw_data, "nacon", None)
        if attr is None:
            raise RuntimeError("mjw_data has neither ncon nor nacon")
        arr = np.asarray(attr.numpy()).reshape(-1)
        return int(np.max(arr)) if arr.size else 0

    def metrics(self) -> dict[str, Any]:
        return {
            "solver_mode": self.solver_mode,
            "overflow_count": int(self.overflow_count),
            "ncon": self.gpu_ncon(),
            "backend_env": "cuda",
            "device_name": "cuda",
        }

    def _refresh_overflow(self) -> None:
        overflow = 0
        ncon = self.gpu_ncon()
        mjw_data = self.solver.mjw_data
        nefc = 0
        if hasattr(mjw_data, "nefc"):
            nefc_arr = np.asarray(mjw_data.nefc.numpy()).reshape(-1)
            if nefc_arr.size:
                nefc = int(np.max(nefc_arr))
        if ncon > self.nconmax:
            overflow += 1
        if nefc > self.njmax:
            overflow += 1
        self.overflow_count = overflow


def make_lab2_sim(bundle: SceneBundle, device: str, num_envs: int):
    """Create the Lab 2 backend. CUDA requests never fall back to CPU."""
    requested = device.lower()
    if requested == "cuda":
        require_cuda()
        return NewtonBatchSim(bundle, num_envs=num_envs, device="cuda")
    if requested == "cpu":
        if int(num_envs) == 1:
            return CpuMuJoCoSim(bundle)
        return CpuBatchSim(bundle, num_envs=num_envs)
    raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")


def _as_batch_q(sim: Any, num_envs: int) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(sim.get_qpos(), dtype=np.float64)
    v = np.asarray(sim.get_qvel(), dtype=np.float64)
    if q.ndim == 1:
        q = np.repeat(q.reshape(1, -1), num_envs, axis=0)
        v = np.repeat(v.reshape(1, -1), num_envs, axis=0)
    return q, v


def run_lab2(
    device: str = "cpu",
    num_envs: int = 1,
    graphed: int = 0,
    record: Path | None = None,
    out_json: Path | None = None,
    render_mp4: Path | None = None,
) -> dict[str, object]:
    """Draw the 10 cm cube and return tracking metrics."""
    if not menagerie_available():
        raise FileNotFoundError("Menagerie UR5e is missing; run tools/setup_menagerie.py")
    if int(num_envs) not in {1, 16}:
        raise ValueError("Lab 2 supports --envs 1 or 16")
    if int(graphed) not in {0, 1}:
        raise ValueError("--graphed must be 0 or 1")
    bundle = build_ur5e_scene(torque_mode=False)
    analytical = AnalyticalModel(bundle.mj_model, bundle.robot_root_body_id)
    sim = make_lab2_sim(bundle, device, int(num_envs))
    traj = build_cube_trajectory(analytical, float(bundle.mj_model.opt.timestep))
    steps = traj["q"].shape[0]
    phases = np.linspace(0.0, 1.0, int(num_envs), endpoint=False)
    q_traj = []
    xyz_traj = []
    qd_traj = []
    for phase in phases:
        shift = int(round(float(phase) * steps)) % steps
        q_traj.append(np.roll(traj["q"], -shift, axis=0))
        qd_traj.append(np.roll(traj["qd"], -shift, axis=0))
        xyz_traj.append(np.roll(traj["xyz"], -shift, axis=0))
    q0 = np.stack([path[0] for path in q_traj], axis=0)
    if int(num_envs) == 1 and not isinstance(sim, (CpuBatchSim, NewtonBatchSim)):
        sim.reset(q0[0])
    else:
        sim.reset(q0)
    errors = []
    peak_torque = 0.0
    q_log = []
    ee_log = []
    graph = None
    if int(graphed) == 1:
        if device != "cuda":
            raise RuntimeError("--graphed 1 requires --device cuda")
        graph = _capture_step_graph(sim)
    for step in range(steps):
        q_batch, v_batch = _as_batch_q(sim, int(num_envs))
        ctrl = np.zeros((int(num_envs), bundle.mj_model.nu), dtype=np.float64)
        ee_step = []
        err_step = []
        for env_i in range(int(num_envs)):
            q = q_batch[env_i]
            v = v_batch[env_i]
            bias = analytical.bias_forces(q, v)
            ctrl[env_i] = q_traj[env_i][step] + bias / KP + KD * qd_traj[env_i][step] / KP
            pos, _rot = analytical.fk_site(q, SITE_NAME)
            ee_step.append(pos)
            err_step.append(float(np.linalg.norm(pos - xyz_traj[env_i][step])))
        if isinstance(sim, (CpuMuJoCoSim, NewtonSim)) and int(num_envs) == 1:
            sim.step(ctrl[0])
            if isinstance(sim, CpuMuJoCoSim):
                peak_torque = max(peak_torque, float(np.max(np.abs(sim.data.qfrc_actuator))))
        else:
            if graph is not None:
                _launch_graphed_step(sim, ctrl, graph)
            else:
                sim.step(ctrl)
            if hasattr(sim, "actuator_force"):
                peak_torque = max(peak_torque, float(np.max(np.abs(sim.actuator_force()))))
        errors.append(err_step)
        q_log.append(q_batch.copy())
        ee_log.append(np.stack(ee_step, axis=0))
    err_arr = np.asarray(errors, dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.square(err_arr))))
    metrics = sim.metrics()
    gate = RMS_GATE_N1_M if int(num_envs) == 1 else RMS_GATE_N16_M
    ncon = int(metrics.get("ncon", 0))
    payload = {
        "lab": "lab_02_ur5e_cube",
        "device_requested": device,
        "device_name": metrics.get("device_name", metrics.get("backend_env", device)),
        "solver_mode": metrics["solver_mode"],
        "overflow_count": int(metrics["overflow_count"]),
        "ncon": ncon,
        "num_envs": int(num_envs),
        "graphed": int(graphed),
        "rms_m": rms,
        "rms_mm": rms * 1000.0,
        "max_error_mm": float(np.max(err_arr) * 1000.0),
        "peak_torque_nm": peak_torque,
        "cube_center": CUBE_CENTER.tolist(),
        "cube_side_m": CUBE_SIDE,
        "steps": int(steps),
        "njmax": int(getattr(sim, "njmax", bundle.njmax)),
        "nconmax": int(getattr(sim, "nconmax", bundle.nconmax)),
        "visual_classes": list(bundle.visual_classes),
        "collider_classes": list(bundle.collider_classes),
        "gate_rms_mm": gate * 1000.0,
        "passed": bool(
            rms < gate
            and peak_torque < PEAK_TORQUE_GATE
            and int(metrics["overflow_count"]) == 0
            and ncon == 0
        ),
    }
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            record,
            qpos=np.stack(q_log, axis=0),
            ee=np.stack(ee_log, axis=0),
            target=np.stack(xyz_traj, axis=1),
            vertices=traj["vertices"],
            cube_center=CUBE_CENTER,
            cube_side=np.array([CUBE_SIDE]),
            num_envs=np.array([int(num_envs)]),
            spacing=np.array(SPACING),
            dt=np.array([bundle.mj_model.opt.timestep]),
        )
        payload["record"] = str(record)
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if render_mp4 is not None:
        if record is None:
            raise ValueError("--render-mp4 requires --record so playback is a separate process")
        script = Path(__file__).resolve().parent / "render_mp4.py"
        subprocess.run(
            [sys.executable, str(script), "--record", str(record), "--out", str(render_mp4)],
            check=True,
        )
        payload["render_mp4"] = str(render_mp4)
    if not payload["passed"]:
        raise RuntimeError(
            "Lab 2 gate failed: "
            f"rms={payload['rms_mm']:.4f} mm, peak_torque={peak_torque:.3f} Nm, "
            f"ncon={ncon}, overflow={payload['overflow_count']}"
        )
    return payload


def _capture_step_graph(sim: Any) -> tuple[Any, Any]:
    """Capture both ping-pong solver directions.

    A CUDA graph keeps the buffer addresses used at capture time. One graph
    cannot follow a later Python swap of ``state_0`` and ``state_1``, so the
    reverse direction is captured as a second graph.
    """
    import warp as wp

    target = sim.solver if hasattr(sim, "solver") else None
    if target is None:
        raise RuntimeError("Graph capture requires a Newton solver")
    graphs = []
    for state_in, state_out in ((sim.state_0, sim.state_1), (sim.state_1, sim.state_0)):
        with wp.ScopedCapture() as capture:
            target.step(state_in, state_out, sim.control, sim.contacts, sim.dt)
        graphs.append(capture.graph)
    sim._graph_phase = 0
    return graphs[0], graphs[1]


def _launch_graphed_step(sim: Any, ctrl: np.ndarray, graphs: tuple[Any, Any]) -> None:
    """Write CTRL_DIRECT, launch the graph for the current buffers, then swap."""
    import warp as wp

    if hasattr(sim, "write_ctrl"):
        sim.write_ctrl(ctrl)
    else:
        field = getattr(getattr(sim.control, "mujoco", None), "ctrl", None)
        field.assign(np.asarray(ctrl, dtype=np.float32).reshape(-1))
    phase = int(getattr(sim, "_graph_phase", 0))
    wp.capture_launch(graphs[phase])
    sim.state_0, sim.state_1 = sim.state_1, sim.state_0
    sim._graph_phase = 1 - phase
    if hasattr(sim, "_refresh_overflow"):
        sim._refresh_overflow()


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the Lab 2 cube draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=1, choices=(1, 16))
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--graphed", type=int, default=0, choices=(0, 1))
    parser.add_argument("--render-mp4", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    payload = run_lab2(
        device=args.device,
        num_envs=args.envs,
        graphed=args.graphed,
        record=args.record,
        out_json=args.out_json,
        render_mp4=args.render_mp4,
    )
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
