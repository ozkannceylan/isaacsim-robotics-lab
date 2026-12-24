"""Lab 3/4 CPU MuJoCo and Newton runtimes with file-path MJCF loading."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.floating_base import _joint_nq_nv, mujoco_to_newton_qpos, mujoco_to_newton_qvel
from shared.robotiq import GRIPPER_OPEN_CTRL, add_bundle_mjcf, arm_torques_to_ctrl, newton_collider_classes
from shared.runtime import CpuMuJoCoSim, NewtonSim, mjw_numpy_vector, require_cuda
from shared.scenes import SceneBundle


def _joint_name_matches(candidate: str | None, wanted: str) -> bool:
    """Return True if a Newton or solver joint label refers to ``wanted``."""
    if not candidate:
        return False
    text = str(candidate)
    leaf = text.split("/")[-1]
    return leaf == wanted or text == wanted or leaf.endswith("_" + wanted) or text.endswith("_" + wanted)


def _unique_joint_index(names: list[str], wanted: str) -> int:
    """Return the unique joint index whose label matches ``wanted``."""
    matches = [index for index, name in enumerate(names) if _joint_name_matches(name, wanted)]
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(f"Joint {wanted!r} matched {matches} in {names}")


def solver_qpos_to_bundle(bundle_model: Any, solver_model: Any, solver_qpos: np.ndarray) -> np.ndarray:
    """Reorder solver ``qpos`` into the bundle MuJoCo joint order."""
    import mujoco

    out = np.zeros(int(bundle_model.nq), dtype=np.float64)
    solver_names = [
        mujoco.mj_id2name(solver_model, mujoco.mjtObj.mjOBJ_JOINT, index) or ""
        for index in range(int(solver_model.njnt))
    ]
    src = np.asarray(solver_qpos, dtype=np.float64).reshape(-1)
    for joint_id in range(int(bundle_model.njnt)):
        name = mujoco.mj_id2name(bundle_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        nq, _nv = _joint_nq_nv(int(bundle_model.jnt_type[joint_id]))
        src_id = _unique_joint_index(solver_names, name)
        src_nq, _src_nv = _joint_nq_nv(int(solver_model.jnt_type[src_id]))
        if src_nq != nq:
            raise RuntimeError(f"Joint {name!r} nq mismatch: solver {src_nq} vs bundle {nq}")
        dst = int(bundle_model.jnt_qposadr[joint_id])
        adr = int(solver_model.jnt_qposadr[src_id])
        out[dst : dst + nq] = src[adr : adr + nq]
    return out


def solver_qvel_to_bundle(bundle_model: Any, solver_model: Any, solver_qvel: np.ndarray) -> np.ndarray:
    """Reorder solver ``qvel`` into the bundle MuJoCo joint order."""
    import mujoco

    out = np.zeros(int(bundle_model.nv), dtype=np.float64)
    solver_names = [
        mujoco.mj_id2name(solver_model, mujoco.mjtObj.mjOBJ_JOINT, index) or ""
        for index in range(int(solver_model.njnt))
    ]
    src = np.asarray(solver_qvel, dtype=np.float64).reshape(-1)
    for joint_id in range(int(bundle_model.njnt)):
        name = mujoco.mj_id2name(bundle_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        _nq, nv = _joint_nq_nv(int(bundle_model.jnt_type[joint_id]))
        src_id = _unique_joint_index(solver_names, name)
        dst = int(bundle_model.jnt_dofadr[joint_id])
        adr = int(solver_model.jnt_dofadr[src_id])
        out[dst : dst + nv] = src[adr : adr + nv]
    return out


def bundle_qpos_to_newton(bundle_model: Any, newton_model: Any, bundle_qpos_newton: np.ndarray, joint_q: np.ndarray) -> np.ndarray:
    """Write bundle-ordered Newton ``qpos`` into the live Newton ``joint_q`` layout."""
    labels = [str(label) for label in list(newton_model.joint_label)]
    starts = np.asarray(
        newton_model.joint_q_start.numpy() if hasattr(newton_model.joint_q_start, "numpy") else newton_model.joint_q_start,
        dtype=np.int32,
    ).reshape(-1)
    coord_count = int(getattr(newton_model, "joint_coord_count", joint_q.size))
    out = np.asarray(joint_q, dtype=np.float32).reshape(-1).copy()
    src = np.asarray(bundle_qpos_newton, dtype=np.float64).reshape(-1)
    import mujoco

    for joint_id in range(int(bundle_model.njnt)):
        name = mujoco.mj_id2name(bundle_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        nq, _nv = _joint_nq_nv(int(bundle_model.jnt_type[joint_id]))
        newton_id = _unique_joint_index(labels, name)
        adr = int(starts[newton_id])
        nxt = int(starts[newton_id + 1]) if newton_id + 1 < starts.size else coord_count
        if nxt - adr != nq:
            raise RuntimeError(f"Newton joint {name!r} coord span {nxt - adr} != bundle nq {nq}")
        dst = int(bundle_model.jnt_qposadr[joint_id])
        out[adr : adr + nq] = src[dst : dst + nq].astype(np.float32)
    return out


def bundle_qvel_to_newton(bundle_model: Any, newton_model: Any, bundle_qvel_newton: np.ndarray, joint_qd: np.ndarray) -> np.ndarray:
    """Write bundle-ordered Newton ``qvel`` into the live Newton ``joint_qd`` layout."""
    labels = [str(label) for label in list(newton_model.joint_label)]
    starts = np.asarray(
        newton_model.joint_qd_start.numpy() if hasattr(newton_model.joint_qd_start, "numpy") else newton_model.joint_qd_start,
        dtype=np.int32,
    ).reshape(-1)
    dof_count = int(getattr(newton_model, "joint_dof_count", joint_qd.size))
    out = np.asarray(joint_qd, dtype=np.float32).reshape(-1).copy()
    src = np.asarray(bundle_qvel_newton, dtype=np.float64).reshape(-1)
    import mujoco

    for joint_id in range(int(bundle_model.njnt)):
        name = mujoco.mj_id2name(bundle_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        _nq, nv = _joint_nq_nv(int(bundle_model.jnt_type[joint_id]))
        newton_id = _unique_joint_index(labels, name)
        adr = int(starts[newton_id])
        nxt = int(starts[newton_id + 1]) if newton_id + 1 < starts.size else dof_count
        if nxt - adr != nv:
            raise RuntimeError(f"Newton joint {name!r} dof span {nxt - adr} != bundle nv {nv}")
        dst = int(bundle_model.jnt_dofadr[joint_id])
        out[adr : adr + nv] = src[dst : dst + nv].astype(np.float32)
    return out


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
        self._step_seq = 0
        self._sync_seq = -1
        self._sync_cache: tuple[Any, Any, list[tuple[int, int]] | None] | None = None
        self.get_data_into_calls = 0
        mj_model = getattr(self.solver, "mj_model", None)
        # Newton may leave the compiled solver at its 0.002 s default. The
        # control loop and MJCF both use the bundle timestep.
        self.dt = float(bundle.mj_model.opt.timestep)
        if mj_model is not None:
            mj_model.opt.timestep = self.dt
            mj_model.geom_gap[:] = 0.0
        mjw_model = getattr(self.solver, "mjw_model", None)
        if mjw_model is not None and hasattr(mjw_model, "geom_gap"):
            gap = mjw_model.geom_gap
            if hasattr(gap, "fill_"):
                gap.fill_(0.0)
        timestep = getattr(getattr(mjw_model, "opt", None), "timestep", None)
        if timestep is not None and hasattr(timestep, "fill_"):
            timestep.fill_(self.dt)
        self.reset()

    def note_solver_step(self) -> None:
        """Invalidate the per-step host snapshot after reset or a solver advance."""
        self._step_seq += 1
        self._sync_seq = -1
        self._sync_cache = None

    def _solver_model_data(self) -> tuple[Any, Any]:
        """Return SolverMuJoCo host model/data without copying Warp state."""
        mj_model = getattr(self.solver, "mj_model", None)
        mj_data = getattr(self.solver, "mj_data", None)
        if mj_model is None or mj_data is None:
            raise RuntimeError("Newton solver does not expose mj_model/mj_data")
        return mj_model, mj_data

    def _solver_mj(self) -> tuple[Any, Any]:
        """Return host model/data, syncing Warp state at most once per step."""
        mj_model, mj_data, _contact_geoms = self.sync_host(0)
        return mj_model, mj_data

    def sync_host(self, world_id: int = 0) -> tuple[Any, Any, list[tuple[int, int]] | None]:
        """Return a cached ``(mj_model, mj_data, contact_geoms)`` snapshot for this step."""
        if self._sync_cache is not None and self._sync_seq == self._step_seq:
            return self._sync_cache
        mj_model, mj_data = self._solver_model_data()
        contact_geoms = None
        if self.solver_mode == "mujoco_warp":
            mjw_data = getattr(self.solver, "mjw_data", None)
            if mjw_data is None:
                raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
            import mujoco_warp
            from shared.contacts import warp_contact_geoms

            self.get_data_into_calls += 1
            mujoco_warp.get_data_into(mj_data, mj_model, mjw_data, world_id=int(world_id))
            contact_geoms = warp_contact_geoms(mjw_data, world_id, int(mj_data.ncon))
            q_host = np.asarray(mj_data.qpos, dtype=np.float64)
            q_ref = mjw_numpy_vector(mjw_data, "qpos", int(mj_model.nq))
            if q_host.shape != q_ref.shape or float(np.max(np.abs(q_host - q_ref))) > 2e-3:
                raise RuntimeError("Newton contact data is stale: host qpos does not match mjw_data.qpos")
            if contact_geoms is not None:
                ngeom = int(mj_model.ngeom)
                for g1, g2 in contact_geoms:
                    if g1 < 0 or g2 < 0 or g1 >= ngeom or g2 >= ngeom:
                        raise RuntimeError(
                            f"Warp contact geom ids ({g1}, {g2}) are outside solver ngeom {ngeom}"
                        )
        else:
            q_host = solver_qpos_to_bundle(
                self.bundle.mj_model,
                mj_model,
                np.asarray(mj_data.qpos, dtype=np.float64),
            )
            q_ref = self.get_qpos()
            if float(np.max(np.abs(q_host[: q_ref.size] - q_ref))) > 2e-3:
                raise RuntimeError("Newton CPU contact data is stale relative to host qpos")
        snapshot = (mj_model, mj_data, contact_geoms)
        self._sync_cache = snapshot
        self._sync_seq = self._step_seq
        return snapshot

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
        from shared.floating_base import articulation_slices

        slices = articulation_slices(self.bundle.mj_model)
        qpos_newton = mujoco_to_newton_qpos(qpos_mj, slices)
        qvel_newton = mujoco_to_newton_qvel(qpos_mj, qvel_mj, slices)
        joint_q = np.asarray(self.state_0.joint_q.numpy(), dtype=np.float32).reshape(-1)
        joint_qd = np.asarray(self.state_0.joint_qd.numpy(), dtype=np.float32).reshape(-1)
        joint_q = bundle_qpos_to_newton(self.bundle.mj_model, self.newton_model, qpos_newton, joint_q)
        joint_qd = bundle_qvel_to_newton(self.bundle.mj_model, self.newton_model, qvel_newton, joint_qd)
        self.state_0.joint_q.assign(joint_q)
        self.state_0.joint_qd.assign(joint_qd)
        import newton

        newton.eval_fk(self.newton_model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, 0.0)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.note_solver_step()
        self._refresh_overflow()

    def step(self, ctrl: np.ndarray | None = None) -> None:
        """Write CTRL_DIRECT commands and advance one step."""
        if ctrl is not None:
            self.write_ctrl(ctrl)
        self.solver_step()

    def get_qpos(self) -> np.ndarray:
        """Return MuJoCo-ordered ``qpos``. CUDA reads ``mjw_data.qpos`` directly."""
        mj_model, mj_data = self._solver_model_data()
        if self.solver_mode == "mujoco_warp":
            mjw_data = getattr(self.solver, "mjw_data", None)
            if mjw_data is None:
                raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
            solver_qpos = mjw_numpy_vector(mjw_data, "qpos", int(mj_model.nq))
        else:
            solver_qpos = np.asarray(mj_data.qpos, dtype=np.float64).copy()
        return solver_qpos_to_bundle(self.bundle.mj_model, mj_model, solver_qpos)

    def get_qvel(self) -> np.ndarray:
        """Return MuJoCo-ordered ``qvel``. CUDA reads ``mjw_data.qvel`` directly."""
        mj_model, mj_data = self._solver_model_data()
        if self.solver_mode == "mujoco_warp":
            mjw_data = getattr(self.solver, "mjw_data", None)
            if mjw_data is None:
                raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
            solver_qvel = mjw_numpy_vector(mjw_data, "qvel", int(mj_model.nv))
        else:
            solver_qvel = np.asarray(mj_data.qvel, dtype=np.float64).copy()
        return solver_qvel_to_bundle(self.bundle.mj_model, mj_model, solver_qvel)

    def device_actuator_length(self) -> np.ndarray:
        """Return CUDA ``mjw_data.actuator_length`` in MuJoCo actuator order."""
        mj_model, _mj_data = self._solver_model_data()
        mjw_data = getattr(self.solver, "mjw_data", None)
        if mjw_data is None:
            raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
        return mjw_numpy_vector(mjw_data, "actuator_length", int(mj_model.nu))

    def device_actuator_velocity(self) -> np.ndarray:
        """Return CUDA ``mjw_data.actuator_velocity`` in MuJoCo actuator order."""
        mj_model, _mj_data = self._solver_model_data()
        mjw_data = getattr(self.solver, "mjw_data", None)
        if mjw_data is None:
            raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
        return mjw_numpy_vector(mjw_data, "actuator_velocity", int(mj_model.nu))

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
        self.note_solver_step()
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
        payload["get_data_into_calls"] = int(self.get_data_into_calls)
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


def sim_solver_mj_model(sim: Any) -> Any:
    """Return the MuJoCo model whose geom/body ids match live contacts."""
    if isinstance(sim, CpuMuJoCoSim):
        return sim.model
    mj_model = getattr(getattr(sim, "solver", None), "mj_model", None)
    if mj_model is None:
        raise RuntimeError("Newton solver does not expose mj_model")
    return mj_model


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
    if isinstance(sim, NewtonFileSim) and sim.solver_mode == "mujoco_warp":
        mj_model, mj_data = sim._solver_model_data()
        return arm_torques_to_ctrl(
            mj_model,
            mj_data,
            tau,
            gripper_ctrl=gripper_ctrl,
            actuator_length=sim.device_actuator_length(),
            actuator_velocity=sim.device_actuator_velocity(),
        )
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

    if live_ncon(sim) == 0:
        return []
    mj_model, mj_data, contact_geoms = sim_mj_model_data(sim)
    pairs: list[tuple[str, str, float]] = []
    ncon = int(mj_data.ncon)
    ngeom = int(mj_model.ngeom)
    if contact_geoms is not None and len(contact_geoms) != ncon:
        raise RuntimeError(f"contact_geoms length {len(contact_geoms)} != ncon {ncon}")
    for i in range(ncon):
        contact = mj_data.contact[i]
        if contact_geoms is None:
            g1, g2 = int(contact.geom1), int(contact.geom2)
        else:
            g1, g2 = int(contact_geoms[i][0]), int(contact_geoms[i][1])
        if g1 < 0 or g2 < 0 or g1 >= ngeom or g2 >= ngeom:
            raise RuntimeError(
                f"contact geom ids ({g1}, {g2}) are outside mj_model.ngeom {ngeom}"
            )
        n1 = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
        n2 = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
        pairs.append((n1, n2, float(contact.dist)))
    return pairs


def obstacle_contacts(sim: Any, obstacle_tokens: tuple[str, ...] = ("box_", "table")) -> list[tuple[str, str, float]]:
    """Return contacts whose names mention an obstacle or table token and ``dist <= 0``."""
    if live_ncon(sim) == 0:
        return []
    hits = []
    for n1, n2, dist in contact_pairs_with_distance(sim):
        if dist > 0.0:
            continue
        joined = f"{n1} {n2}"
        if any(token in joined for token in obstacle_tokens):
            hits.append((n1, n2, dist))
    return hits


def sim_runtime_metrics(sim: Any, n_steps: int, wall_s: float, ncon_max: int) -> dict[str, float | int]:
    """Return apples-to-apples step-cost fields for Lab 3/4 JSON payloads."""
    steps = max(int(n_steps), 1)
    return {
        "get_data_into_calls": int(getattr(sim, "get_data_into_calls", 0)),
        "wall_s": float(wall_s),
        "ms_per_step": float(1000.0 * float(wall_s) / float(steps)),
        "ncon_max": int(ncon_max),
    }
