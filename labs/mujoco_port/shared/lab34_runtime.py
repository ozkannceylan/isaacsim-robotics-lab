"""Lab 3/4 CPU MuJoCo and Newton runtimes with file-path MJCF loading."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.robotiq import GRIPPER_OPEN_CTRL, add_bundle_mjcf, arm_torques_to_ctrl, newton_collider_classes
from shared.runtime import CpuMuJoCoSim, NewtonSim, require_cuda
from shared.scenes import SceneBundle


class NewtonFileSim(NewtonSim):
    """NewtonSim that loads MJCF from ``bundle.xml_path`` instead of XML text."""

    def __init__(self, bundle: SceneBundle, device: str = "cuda") -> None:
        requested = (device or "cuda").lower()
        if requested not in {"cuda", "newton-cpu"}:
            raise ValueError(f"NewtonFileSim device must be 'cuda' or 'newton-cpu', got {device!r}")
        if requested == "cuda":
            require_cuda()
            warp_device = "cuda"
            use_cpu = False
            self.solver_mode = "mujoco_warp"
        else:
            warp_device = "cpu"
            use_cpu = True
            self.solver_mode = "newton_cpu"

        import newton
        from newton.solvers import SolverMuJoCo

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.default_shape_cfg.gap = 0.0
        add_bundle_mjcf(builder, bundle)
        self.newton_model = builder.finalize(device=warp_device)
        self.solver = SolverMuJoCo(
            self.newton_model,
            use_mujoco_cpu=use_cpu,
            use_mujoco_contacts=True,
            include_sites=True,
            skip_visual_only_geoms=True,
            njmax=int(bundle.njmax),
            nconmax=int(bundle.nconmax),
        )
        if requested == "cuda" and bool(getattr(self.solver, "use_mujoco_cpu", False)):
            raise RuntimeError("CUDA run built a CPU MuJoCo solver")
        self.bundle = bundle
        self.device = requested
        self.state_0 = self.newton_model.state()
        self.state_1 = self.newton_model.state()
        self.control = self.newton_model.control()
        self.contacts = None
        self.njmax = int(bundle.njmax)
        self.nconmax = int(bundle.nconmax)
        self.overflow_count = 0
        mj_model = getattr(self.solver, "mj_model", None)
        self.dt = float(bundle.mj_model.opt.timestep if mj_model is None else mj_model.opt.timestep)
        if mj_model is not None:
            mj_model.opt.timestep = self.dt
            mj_model.geom_gap[:] = 0.0
        mjw_model = getattr(self.solver, "mjw_model", None)
        if mjw_model is not None and hasattr(mjw_model, "geom_gap"):
            gap = mjw_model.geom_gap
            if hasattr(gap, "fill_"):
                gap.fill_(0.0)
        self.reset()

    def _solver_mj(self) -> tuple[Any, Any]:
        """Return the SolverMuJoCo host model/data, syncing Warp state on CUDA."""
        mj_model = getattr(self.solver, "mj_model", None)
        mj_data = getattr(self.solver, "mj_data", None)
        if mj_model is None or mj_data is None:
            raise RuntimeError("Newton solver does not expose mj_model/mj_data")
        if self.solver_mode == "mujoco_warp":
            mjw_data = getattr(self.solver, "mjw_data", None)
            if mjw_data is None:
                raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
            import mujoco_warp

            mujoco_warp.get_data_into(mj_data, mj_model, mjw_data, world_id=0)
        return mj_model, mj_data

    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        """Write MuJoCo ``qpos`` / ``qvel`` into the Newton hinge prefix.

        Robotiq closed-loop conversion adds extra Newton ball coordinates, so
        the MuJoCo 14-vector cannot be assigned onto the full ``joint_q``.
        """
        reset_fn = getattr(self.solver, "reset", None)
        if callable(reset_fn):
            reset_fn(self.state_0)
        qpos_mj = self.bundle.mj_model.qpos0.copy() if qpos is None else np.asarray(qpos, dtype=np.float64)
        qvel_mj = np.zeros(self.bundle.mj_model.nv) if qvel is None else np.asarray(qvel, dtype=np.float64)
        joint_q = np.asarray(self.state_0.joint_q.numpy(), dtype=np.float32).reshape(-1)
        joint_qd = np.asarray(self.state_0.joint_qd.numpy(), dtype=np.float32).reshape(-1)
        nq = int(self.bundle.mj_model.nq)
        nv = int(self.bundle.mj_model.nv)
        if joint_q.size < nq or joint_qd.size < nv:
            raise RuntimeError(
                f"Newton joint state is smaller than MuJoCo nq/nv: {joint_q.size}/{joint_qd.size} vs {nq}/{nv}"
            )
        joint_q[:nq] = qpos_mj.astype(np.float32)
        joint_qd[:nv] = qvel_mj.astype(np.float32)
        self.state_0.joint_q.assign(joint_q)
        self.state_0.joint_qd.assign(joint_qd)
        import newton

        newton.eval_fk(self.newton_model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, 0.0)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._refresh_overflow()

    def get_qpos(self) -> np.ndarray:
        """Return MuJoCo-ordered ``qpos`` from the SolverMuJoCo host state."""
        _mj_model, mj_data = self._solver_mj()
        return np.asarray(mj_data.qpos, dtype=np.float64).copy()

    def get_qvel(self) -> np.ndarray:
        """Return MuJoCo-ordered ``qvel`` from the SolverMuJoCo host state."""
        _mj_model, mj_data = self._solver_mj()
        return np.asarray(mj_data.qvel, dtype=np.float64).copy()

    def write_ctrl(self, ctrl: np.ndarray) -> None:
        """Write CTRL_DIRECT actuator commands."""
        field = getattr(getattr(self.control, "mujoco", None), "ctrl", None)
        if field is None or not hasattr(field, "assign"):
            raise RuntimeError("Newton control.mujoco.ctrl is missing; CTRL_DIRECT path unavailable")
        field.assign(np.asarray(ctrl, dtype=np.float32).reshape(-1))

    def solver_step(self) -> None:
        """Advance one solver step and swap the ping-pong states."""
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._refresh_overflow()

    def gpu_nacon(self) -> int:
        """Return the live Warp contact count from ``mjw_data.nacon`` / ``ncon``."""
        mjw_data = getattr(self.solver, "mjw_data", None)
        if mjw_data is None:
            raise RuntimeError("GPU solver is missing mjw_data")
        attr = getattr(mjw_data, "nacon", None)
        if attr is None:
            attr = getattr(mjw_data, "ncon", None)
        if attr is None:
            raise RuntimeError("mjw_data has neither nacon nor ncon")
        arr = np.asarray(attr.numpy()).reshape(-1)
        return int(np.max(arr)) if arr.size else 0

    def actuator_force(self) -> np.ndarray:
        """Read ``mjw_data.qfrc_actuator`` in one host copy when available."""
        mjw_data = getattr(self.solver, "mjw_data", None)
        qfrc = getattr(mjw_data, "qfrc_actuator", None) if mjw_data is not None else None
        if qfrc is not None and hasattr(qfrc, "numpy"):
            return np.asarray(qfrc.numpy(), dtype=np.float64).reshape(-1)
        mj_data = getattr(self.solver, "mj_data", None)
        if mj_data is None:
            raise RuntimeError("Newton solver is missing actuator forces")
        return np.asarray(mj_data.qfrc_actuator, dtype=np.float64).copy()

    def metrics(self) -> dict[str, Any]:
        payload = super().metrics()
        if self.solver_mode == "mujoco_warp":
            payload["ncon"] = self.gpu_nacon()
            payload["nacon"] = payload["ncon"]
        payload["device_name"] = "cuda" if self.solver_mode == "mujoco_warp" else "newton-cpu"
        payload["collider_classes"] = list(newton_collider_classes(self.bundle.collider_classes))
        return payload


def make_lab34_sim(bundle: SceneBundle, device: str):
    """Create a Lab 3/4 backend. CUDA requests never fall back to CPU."""
    requested = device.lower()
    if requested == "cuda":
        require_cuda()
        return NewtonFileSim(bundle, device="cuda")
    if requested == "cpu":
        return CpuMuJoCoSim(bundle)
    if requested == "newton-cpu":
        return NewtonFileSim(bundle, device="newton-cpu")
    raise ValueError(f"device must be 'cuda', 'cpu', or 'newton-cpu', got {device!r}")


def sim_mj_model_data(sim: Any) -> tuple[Any, Any, list[tuple[int, int]] | None]:
    """Return ``(mj_model, mj_data, contact_geoms)`` for contact-force reads."""
    if isinstance(sim, CpuMuJoCoSim):
        return sim.model, sim.data, None
    from shared.runtime import sync_sim_world

    if isinstance(sim, NewtonSim):
        return sync_sim_world(sim, 0)
    raise TypeError(f"Unsupported sim type {type(sim)!r}")


def sim_arm_torques_to_ctrl(sim: Any, tau: np.ndarray, gripper_ctrl: float = GRIPPER_OPEN_CTRL) -> np.ndarray:
    """Invert Menagerie servos from the live ``actuator_length`` / ``actuator_velocity``."""
    mj_model, mj_data, _contact_geoms = sim_mj_model_data(sim)
    return arm_torques_to_ctrl(mj_model, mj_data, tau, gripper_ctrl=gripper_ctrl)


def live_ncon(sim: Any) -> int:
    """Return a fresh contact count. CUDA uses ``mjw_data.nacon``."""
    if isinstance(sim, CpuMuJoCoSim):
        return int(sim.data.ncon)
    if isinstance(sim, NewtonFileSim) and sim.solver_mode == "mujoco_warp":
        return int(sim.gpu_nacon())
    metrics = sim.metrics()
    return int(metrics.get("ncon", 0))


def contact_pairs_with_distance(sim: Any) -> list[tuple[str, str, float]]:
    """Return contacting geom-name pairs and signed distances after a host sync."""
    import mujoco

    mj_model, mj_data, contact_geoms = sim_mj_model_data(sim)
    pairs: list[tuple[str, str, float]] = []
    ncon = int(mj_data.ncon)
    for i in range(ncon):
        contact = mj_data.contact[i]
        if contact_geoms is None:
            g1, g2 = int(contact.geom1), int(contact.geom2)
        else:
            g1, g2 = int(contact_geoms[i][0]), int(contact_geoms[i][1])
        n1 = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
        n2 = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
        pairs.append((n1, n2, float(contact.dist)))
    return pairs


def obstacle_contacts(sim: Any, obstacle_tokens: tuple[str, ...] = ("box_", "table")) -> list[tuple[str, str, float]]:
    """Return contacts whose names mention an obstacle or table token and ``dist <= 0``."""
    hits = []
    for n1, n2, dist in contact_pairs_with_distance(sim):
        if dist > 0.0:
            continue
        joined = f"{n1} {n2}"
        if any(token in joined for token in obstacle_tokens):
            hits.append((n1, n2, dist))
    return hits
