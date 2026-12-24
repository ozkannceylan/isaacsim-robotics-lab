"""Newton and CPU MuJoCo runtimes with explicit capacities and CTRL_DIRECT."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from shared.scenes import SceneBundle


def label_matches(candidate: str | None, wanted: str) -> bool:
    """Return True if a label is ``wanted`` or a unique ``wanted_<index>`` suffix."""
    if not candidate:
        return False
    leaf = str(candidate).split("/")[-1]
    if leaf == wanted or candidate == wanted:
        return True
    prefix = f"{wanted}_"
    return leaf.startswith(prefix) and leaf[len(prefix) :].isdigit()


def resolve_named_id(mj_model: Any, obj_type: Any, name: str) -> int:
    """Resolve an id by exact name or unique Newton suffix. Ambiguity raises."""
    exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
    if exact >= 0:
        return exact
    counts = {
        mujoco.mjtObj.mjOBJ_GEOM: int(mj_model.ngeom),
        mujoco.mjtObj.mjOBJ_BODY: int(mj_model.nbody),
        mujoco.mjtObj.mjOBJ_SITE: int(mj_model.nsite),
    }
    if obj_type not in counts:
        raise RuntimeError(f"Unsupported MuJoCo object type for name lookup: {obj_type}")
    matches = [
        index
        for index in range(counts[obj_type])
        if label_matches(mujoco.mj_id2name(mj_model, obj_type, index), name)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RuntimeError(f"MuJoCo object {name!r} was not found")
    raise RuntimeError(f"MuJoCo object {name!r} matched multiple ids: {matches}")


def _to_numpy(value: Any) -> np.ndarray:
    """Convert Warp arrays or sequences to NumPy."""
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def mjw_numpy_vector(mjw_data: Any, field: str, size: int) -> np.ndarray:
    """Read a MuJoCo-ordered Warp vector with shape ``(nworld, size)`` or ``(size,)``."""
    attr = getattr(mjw_data, field, None)
    if attr is None or not hasattr(attr, "numpy"):
        raise RuntimeError(f"mjw_data.{field} is missing")
    arr = np.asarray(attr.numpy(), dtype=np.float64)
    width = int(size)
    if arr.ndim == 2:
        if int(arr.shape[1]) != width:
            raise RuntimeError(f"mjw_data.{field} shape {arr.shape} expected (*, {width})")
        return arr[0].copy()
    flat = arr.reshape(-1)
    if int(flat.size) != width:
        raise RuntimeError(f"mjw_data.{field} size {flat.size} expected {width}")
    return flat.copy()


def require_cuda() -> None:
    """Raise if Warp CUDA is unavailable. Never falls back to CPU."""
    try:
        import warp as wp
    except Exception as exc:
        raise RuntimeError(f"CUDA device requested but Warp import failed: {exc}") from exc
    if not bool(wp.is_cuda_available()):
        raise RuntimeError("CUDA device requested but warp.is_cuda_available() is false")
    try:
        probe = wp.zeros(1, device="cuda")
        del probe
    except Exception as exc:
        raise RuntimeError(f"CUDA device requested but allocation failed: {exc}") from exc


class CpuMuJoCoSim:
    """Reference ``mujoco.MjData`` backend. ``solver_mode`` is ``mujoco_cpu``."""

    def __init__(self, bundle: SceneBundle) -> None:
        self.bundle = bundle
        self.model = bundle.mj_model
        self.data = mujoco.MjData(self.model)
        self.solver_mode = "mujoco_cpu"
        self.overflow_count = 0
        self.njmax = int(bundle.njmax)
        self.nconmax = int(bundle.nconmax)
        self.dt = float(self.model.opt.timestep)
        mujoco.mj_forward(self.model, self.data)
        self._refresh_overflow()

    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        """Reset state and optionally write ``qpos`` / ``qvel``."""
        mujoco.mj_resetData(self.model, self.data)
        if qpos is not None:
            self.data.qpos[:] = np.asarray(qpos, dtype=np.float64).reshape(self.model.nq)
        if qvel is not None:
            self.data.qvel[:] = np.asarray(qvel, dtype=np.float64).reshape(self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self._refresh_overflow()

    def step(self, ctrl: np.ndarray | None = None) -> None:
        """Apply native actuator controls and advance one step."""
        if ctrl is not None:
            self.data.ctrl[:] = np.asarray(ctrl, dtype=np.float64).reshape(self.model.nu)
        mujoco.mj_step(self.model, self.data)
        self._refresh_overflow()

    def get_qpos(self) -> np.ndarray:
        return self.data.qpos.copy()

    def get_qvel(self) -> np.ndarray:
        return self.data.qvel.copy()

    def metrics(self) -> dict[str, Any]:
        """Return backend metrics. CPU green does not certify GPU parity."""
        return {
            "solver_mode": self.solver_mode,
            "overflow_count": int(self.overflow_count),
            "ncon": int(self.data.ncon),
            "nefc": int(self.data.nefc),
            "backend_env": "cpu",
        }

    def _refresh_overflow(self) -> None:
        overflow = 0
        if int(self.data.ncon) > self.nconmax:
            overflow += 1
        if int(self.data.nefc) > self.njmax:
            overflow += 1
        self.overflow_count = overflow


class NewtonSim:
    """Newton ``SolverMuJoCo`` runtime for CUDA Warp or explicit Newton CPU."""

    def __init__(self, bundle: SceneBundle, device: str = "cuda") -> None:
        requested = (device or "cuda").lower()
        if requested not in {"cuda", "newton-cpu"}:
            raise ValueError(f"NewtonSim device must be 'cuda' or 'newton-cpu', got {device!r}")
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

        xml_text = bundle.xml_path.read_text(encoding="utf-8")
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        # Match MuJoCo CPU contact generation: Newton defaults geom gap to 0.1 m,
        # which reports speculative free-space contacts on Menagerie UR5e.
        builder.default_shape_cfg.gap = 0.0
        builder.add_mjcf(
            xml_text,
            parse_meshes=True,
            parse_visuals=True,
            visual_classes=bundle.visual_classes or ("visual",),
            collider_classes=bundle.collider_classes or ("collision",),
            force_show_colliders=False,
            ctrl_direct=True,
            enable_self_collisions=True,
        )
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

    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        """Write MuJoCo-ordered state into Newton after converting free-joint quats."""
        from shared.floating_base import mujoco_to_newton_qpos, mujoco_to_newton_qvel

        reset_fn = getattr(self.solver, "reset", None)
        if callable(reset_fn):
            reset_fn(self.state_0)
        qpos_mj = self.bundle.mj_model.qpos0.copy() if qpos is None else np.asarray(qpos, dtype=np.float64)
        qvel_mj = np.zeros(self.bundle.mj_model.nv) if qvel is None else np.asarray(qvel, dtype=np.float64)
        from shared.floating_base import articulation_slices

        slices = articulation_slices(self.bundle.mj_model)
        joint_q = mujoco_to_newton_qpos(qpos_mj, slices)
        joint_qd = mujoco_to_newton_qvel(qpos_mj, qvel_mj, slices)
        self.state_0.joint_q.assign(joint_q.astype(np.float32))
        self.state_0.joint_qd.assign(joint_qd.astype(np.float32))
        import newton

        newton.eval_fk(self.newton_model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, 0.0)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._refresh_overflow()

    def step(self, ctrl: np.ndarray | None = None) -> None:
        """Write ``control.mujoco.ctrl`` (CTRL_DIRECT) and advance one step."""
        if ctrl is not None:
            field = getattr(getattr(self.control, "mujoco", None), "ctrl", None)
            if field is None or not hasattr(field, "assign"):
                raise RuntimeError("Newton control.mujoco.ctrl is missing; CTRL_DIRECT path unavailable")
            field.assign(np.asarray(ctrl, dtype=np.float32).reshape(-1))
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._refresh_overflow()

    def get_qpos(self) -> np.ndarray:
        from shared.floating_base import articulation_slices, newton_to_mujoco_qpos

        raw = _to_numpy(self.state_0.joint_q).reshape(-1)
        return newton_to_mujoco_qpos(raw, articulation_slices(self.bundle.mj_model))

    def get_qvel(self) -> np.ndarray:
        from shared.floating_base import articulation_slices, newton_to_mujoco_qvel

        q_newton = _to_numpy(self.state_0.joint_q).reshape(-1)
        qd = _to_numpy(self.state_0.joint_qd).reshape(-1)
        return newton_to_mujoco_qvel(q_newton, qd, articulation_slices(self.bundle.mj_model))

    def metrics(self) -> dict[str, Any]:
        mj_data = getattr(self.solver, "mj_data", None)
        return {
            "solver_mode": self.solver_mode,
            "overflow_count": int(self.overflow_count),
            "ncon": int(getattr(mj_data, "ncon", 0) or 0),
            "nefc": int(getattr(mj_data, "nefc", 0) or 0),
            "backend_env": "cuda" if self.solver_mode == "mujoco_warp" else "newton-cpu",
        }

    def _refresh_overflow(self) -> None:
        overflow = 0
        mj_data = getattr(self.solver, "mj_data", None)
        mjw_data = getattr(self.solver, "mjw_data", None)
        ncon = int(getattr(mj_data, "ncon", 0) or 0)
        nefc = int(getattr(mj_data, "nefc", 0) or 0)
        if mjw_data is not None:
            ncon_attr = getattr(mjw_data, "ncon", None)
            if ncon_attr is None:
                ncon_attr = getattr(mjw_data, "nacon", None)
            if ncon_attr is not None:
                ncon_arr = _to_numpy(ncon_attr).reshape(-1)
                if ncon_arr.size:
                    ncon = max(ncon, int(np.max(ncon_arr)))
            if hasattr(mjw_data, "nefc"):
                nefc_arr = _to_numpy(mjw_data.nefc).reshape(-1)
                if nefc_arr.size:
                    nefc = max(nefc, int(np.max(nefc_arr)))
        if ncon > self.nconmax:
            overflow += 1
        if nefc > self.njmax:
            overflow += 1
        self.overflow_count = overflow


def sync_sim_world(sim: Any, world_id: int = 0) -> tuple[Any, Any, list[tuple[int, int]] | None]:
    """Return synced ``(mj_model, mj_data, contact_geoms)`` for contact reads."""
    if isinstance(sim, CpuMuJoCoSim):
        return sim.model, sim.data, None
    sync_host = getattr(sim, "sync_host", None)
    if callable(sync_host):
        return sync_host(int(world_id))
    if not isinstance(sim, NewtonSim):
        raise TypeError(f"Unsupported sim type {type(sim)!r}")
    from shared.contacts import warp_contact_geoms

    mj_model = getattr(sim.solver, "mj_model", None)
    mj_data = getattr(sim.solver, "mj_data", None)
    if mj_model is None or mj_data is None:
        raise RuntimeError("Newton solver does not expose mj_model/mj_data")
    contact_geoms = None
    if sim.solver_mode == "mujoco_warp":
        mjw_data = getattr(sim.solver, "mjw_data", None)
        if mjw_data is None:
            raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
        import mujoco_warp

        mujoco_warp.get_data_into(mj_data, mj_model, mjw_data, world_id=int(world_id))
        contact_geoms = warp_contact_geoms(mjw_data, world_id, int(mj_data.ncon))
        q_host = np.asarray(mj_data.qpos, dtype=np.float64)
        q_ref = mjw_numpy_vector(mjw_data, "qpos", int(mj_model.nq))
        if q_host.shape != q_ref.shape or float(np.max(np.abs(q_host - q_ref))) > 2e-3:
            raise RuntimeError("Newton contact data is stale: host qpos does not match mjw_data.qpos")
    else:
        q_host = np.asarray(mj_data.qpos, dtype=np.float64)
        q_ref = sim.get_qpos()
        if float(np.max(np.abs(q_host[: q_ref.size] - q_ref))) > 2e-3:
            # CPU Newton solver usually keeps mj_data live; still verify.
            raise RuntimeError("Newton CPU contact data is stale relative to joint_q")
    return mj_model, mj_data, contact_geoms
