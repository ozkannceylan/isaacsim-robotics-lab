"""Device probing, MJCF include inlining, and Newton / MuJoCo simulation backends."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kinematics import NUM_JOINTS, Q_HOME, fk_tool0

LAB_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = LAB_DIR / "models"

_PLANE_TAGS = {"plane"}


def resolve_device(requested: str = "auto") -> str:
    """Pick ``cuda`` or ``cpu`` without crashing when Warp/CUDA is missing.

    Args:
        requested: ``auto``, ``cuda``, or ``cpu``.

    Returns:
        Resolved device string.
    """
    requested = (requested or "auto").lower()
    if requested == "cpu":
        return "cpu"
    cuda_ok = False
    try:
        import warp as wp

        if bool(getattr(wp, "is_cuda_available", lambda: False)()):
            try:
                probe = wp.zeros(1, device="cuda")
                del probe
                cuda_ok = True
            except Exception:
                cuda_ok = False
    except Exception:
        cuda_ok = False
    if requested == "cuda":
        return "cuda" if cuda_ok else "cpu"
    return "cuda" if cuda_ok else "cpu"


def newton_available() -> bool:
    """Return True if the Newton package can be imported."""
    try:
        import newton  # noqa: F401

        return True
    except Exception:
        return False


def resolve_backend(requested: str = "auto") -> str:
    """Resolve ``auto|newton|mujoco`` to a concrete backend name."""
    requested = (requested or "auto").lower()
    if requested == "mujoco":
        return "mujoco"
    if requested == "newton":
        if not newton_available():
            raise RuntimeError("Newton backend requested but newton is not installed")
        return "newton"
    return "newton" if newton_available() else "mujoco"


def _is_plane_geom(elem: ET.Element) -> bool:
    """Return True if an XML element is a plane geom."""
    return elem.tag == "geom" and elem.get("type", "") in _PLANE_TAGS


def strip_plane_geoms(root: ET.Element) -> None:
    """Remove worldbody plane geoms so multi-world scenes share one ground."""
    worldbody = root.find("worldbody")
    if worldbody is None:
        return
    for child in list(worldbody):
        if _is_plane_geom(child):
            worldbody.remove(child)


def _merge_included_root(parent: ET.Element, included: ET.Element) -> None:
    """Merge an included MJCF ``<mujoco>`` tree into ``parent``."""
    singleton_tags = {"compiler", "option", "size", "statistic", "visual", "default"}
    parent_tags = {child.tag for child in list(parent)}
    insert_at = 0
    for child in list(included):
        if child.tag in singleton_tags:
            if child.tag not in parent_tags:
                parent.insert(insert_at, child)
                insert_at += 1
                parent_tags.add(child.tag)
            continue
        if child.tag == "worldbody":
            parent_wb = parent.find("worldbody")
            if parent_wb is None:
                parent.append(child)
            else:
                for grandchild in list(child):
                    parent_wb.append(grandchild)
            continue
        existing = parent.find(child.tag)
        if existing is None:
            parent.append(child)
        else:
            for grandchild in list(child):
                existing.append(grandchild)


def _inline_includes(root: ET.Element, base_dir: Path, stack: tuple[Path, ...] = ()) -> None:
    """Recursively replace ``<include file=...>`` with merged MJCF content."""
    for include in list(root.findall("include")):
        rel = include.get("file")
        if not rel:
            root.remove(include)
            continue
        inc_path = (base_dir / rel).resolve()
        if inc_path in stack:
            raise ValueError(f"Cyclic MJCF include: {inc_path}")
        included_tree = ET.parse(inc_path)
        included_root = included_tree.getroot()
        _inline_includes(included_root, inc_path.parent, stack + (inc_path,))
        _merge_included_root(root, included_root)
        root.remove(include)
    # Nested includes that lived on merged children are already expanded.


def resolve_mjcf_with_includes(mjcf_path: Path) -> str:
    """Return MJCF text with every relative ``<include>`` inlined.

    Args:
        mjcf_path: Path to a robot or scene XML file.

    Returns:
        Self-contained MJCF XML string.
    """
    path = Path(mjcf_path).resolve()
    tree = ET.parse(path)
    root = tree.getroot()
    _inline_includes(root, path.parent, (path,))
    return ET.tostring(root, encoding="unicode")


def _xml_with_optional_floor(xml_text: str, add_ground: bool) -> str:
    """Ensure a CPU MuJoCo scene has a floor plane when requested."""
    root = ET.fromstring(xml_text)
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    has_plane = any(_is_plane_geom(child) for child in list(worldbody))
    if add_ground and not has_plane:
        plane = ET.Element("geom", {"name": "floor", "type": "plane", "size": "2 2 0.1", "rgba": "0.92 0.92 0.92 1"})
        worldbody.insert(0, plane)
    if not add_ground:
        strip_plane_geoms(root)
    return ET.tostring(root, encoding="unicode")


def build_newton_scene(
    mjcf_path: Path,
    num_envs: int = 1,
    spacing: tuple[float, float, float] = (1.8, 1.8, 0.0),
    device: str = "cpu",
    use_cpu_solver: bool = False,
    add_ground: bool = True,
    njmax: int | None = None,
    nconmax: int | None = None,
) -> tuple[Any, Any]:
    """Build a Newton model and ``SolverMuJoCo`` from a local MJCF file.

    Robot MJCFs omit the floor. The ground plane is added once on the root
    builder so ``replicate`` does not stamp overlapping world planes.

    Args:
        mjcf_path: Scene or robot MJCF.
        num_envs: Number of replicated worlds.
        spacing: XY grid spacing used when ``num_envs > 1``.
        device: Warp device string.
        use_cpu_solver: Forwarded to ``SolverMuJoCo(use_mujoco_cpu=...)``.
        add_ground: Add a single global ground plane.
        njmax: Optional constraint capacity.
        nconmax: Optional contact capacity.

    Returns:
        ``(model, solver)``.
    """
    import newton
    from newton.solvers import SolverMuJoCo

    xml_text = resolve_mjcf_with_includes(Path(mjcf_path))
    root = ET.fromstring(xml_text)
    strip_plane_geoms(root)
    xml_text = ET.tostring(root, encoding="unicode")

    robot = newton.ModelBuilder()
    add_kwargs = dict(
        parse_sites=True,
        parse_visuals=True,
        parse_mujoco_options=True,
        up_axis=newton.Axis.Z,
        collapse_fixed_joints=False,
    )
    robot.add_mjcf(xml_text, **add_kwargs)

    scene = newton.ModelBuilder()
    if num_envs <= 1:
        scene.add_world(robot)
    else:
        scene.replicate(robot, copy_count=int(num_envs), spacing=spacing)
    if add_ground and hasattr(scene, "add_ground_plane"):
        scene.add_ground_plane()
    model = scene.finalize(device=device)

    solver_kwargs: dict[str, Any] = dict(
        separate_worlds=True,
        use_mujoco_cpu=bool(use_cpu_solver),
        use_mujoco_contacts=True,
        include_sites=True,
    )
    if njmax is not None:
        solver_kwargs["njmax"] = int(njmax)
    if nconmax is not None:
        solver_kwargs["nconmax"] = int(nconmax)
    solver = SolverMuJoCo(model, **solver_kwargs)
    return model, solver


def _to_numpy(value: Any) -> np.ndarray:
    """Convert Warp arrays, torch tensors, or sequences to NumPy."""
    if value is None:
        return np.zeros(0)
    if hasattr(value, "numpy"):
        try:
            return np.asarray(value.numpy())
        except Exception:
            pass
    if hasattr(value, "detach"):
        return np.asarray(value.detach().cpu().numpy())
    return np.asarray(value)


@dataclass
class ForceReading:
    """Per-environment vertical contact force sample."""

    force_n: np.ndarray
    source: str
    ok: bool


def read_probe_normal_force(
    solver: Any,
    model: Any | None = None,
    data: Any | None = None,
    num_envs: int = 1,
    probe_geom_name: str = "probe_tip",
    table_geom_name: str = "table_top",
) -> ForceReading:
    """Read per-env vertical probe/table contact force without crashing.

    Tries MuJoCo Warp ``mjw_data``, then CPU ``mj_data`` + ``mj_contactForce``,
    then a Newton ``ee_force`` sensor. Missing attributes yield zeros.

    Args:
        solver: Newton solver or a MuJoCo CPU backend.
        model: Optional MuJoCo model (CPU path).
        data: Optional MuJoCo data or list of data (CPU path).
        num_envs: Batch size.
        probe_geom_name: Probe geom name.
        table_geom_name: Table geom name.

    Returns:
        ``ForceReading`` with shape ``(num_envs,)``.
    """
    forces = np.zeros(int(num_envs), dtype=np.float64)

    # CPU MuJoCo backend path.
    mj_model = model
    mj_data = data
    if mj_model is None:
        mj_model = getattr(solver, "mj_model", None)
    if mj_data is None:
        mj_data = getattr(solver, "mj_data", None)

    mjw_data = getattr(solver, "mjw_data", None)
    if mjw_data is not None and mj_model is not None:
        try:
            warp_forces = _read_warp_contact_forces(
                mj_model, mjw_data, solver, num_envs, probe_geom_name, table_geom_name
            )
            if warp_forces is not None:
                return ForceReading(warp_forces, "mjw_data", True)
        except Exception:
            pass

    if mj_model is not None and mj_data is not None:
        try:
            cpu_forces = _read_cpu_contact_forces(
                mj_model, mj_data, num_envs, probe_geom_name, table_geom_name
            )
            return ForceReading(cpu_forces, "mj_contactForce", True)
        except Exception:
            pass

    return ForceReading(forces, "unavailable", False)


def _geom_id(mj_model: Any, name: str) -> int:
    """Look up a MuJoCo geom id, returning -1 when missing."""
    import mujoco

    return int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name))


def _vertical_force_from_contacts(
    mj_model: Any,
    mj_data: Any,
    probe_id: int,
    table_id: int,
) -> float:
    """Sum world-Z contact force on the probe against the table."""
    import mujoco

    total = 0.0
    ncon = int(getattr(mj_data, "ncon", 0))
    for i in range(ncon):
        contact = mj_data.contact[i]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        pair = {g1, g2}
        if probe_id >= 0 and table_id >= 0:
            if pair != {probe_id, table_id}:
                continue
        elif probe_id >= 0 and probe_id not in pair:
            continue
        wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(mj_model, mj_data, i, wrench)
        normal = np.asarray(contact.frame[:3], dtype=np.float64)
        # Report a positive pressing magnitude along world Z.
        fz = float(wrench[0] * normal[2])
        if g2 == table_id:
            fz = -fz
        total += abs(fz) if table_id >= 0 else abs(float(wrench[0]))
    return total


def _read_force_sensor(mj_model: Any, mj_data: Any) -> float | None:
    """Read the ``ee_force`` site sensor Z component when present."""
    import mujoco

    sid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "ee_force"))
    if sid < 0:
        return None
    adr = int(mj_model.sensor_adr[sid])
    dim = int(mj_model.sensor_dim[sid])
    values = np.asarray(mj_data.sensordata[adr : adr + dim], dtype=np.float64)
    if values.size >= 3:
        return float(values[2])
    return float(values[0]) if values.size else None


def _read_cpu_contact_forces(
    mj_model: Any,
    mj_data: Any,
    num_envs: int,
    probe_geom_name: str,
    table_geom_name: str,
) -> np.ndarray:
    """Read contact forces from one or many CPU ``MjData`` instances."""
    probe_id = _geom_id(mj_model, probe_geom_name)
    table_id = _geom_id(mj_model, table_geom_name)
    if isinstance(mj_data, (list, tuple)):
        out = np.zeros(len(mj_data), dtype=np.float64)
        for i, data_i in enumerate(mj_data):
            out[i] = _vertical_force_from_contacts(mj_model, data_i, probe_id, table_id)
        return out
    force = _vertical_force_from_contacts(mj_model, mj_data, probe_id, table_id)
    out = np.zeros(max(int(num_envs), 1), dtype=np.float64)
    out[0] = force
    return out


def _read_warp_contact_forces(
    mj_model: Any,
    mjw_data: Any,
    solver: Any,
    num_envs: int,
    probe_geom_name: str,
    table_geom_name: str,
) -> np.ndarray | None:
    """Best-effort Warp contact-force read. Returns None if fields are missing."""
    contact = getattr(mjw_data, "contact", None)
    ncon = getattr(mjw_data, "ncon", None)
    if contact is None:
        return None
    # Prefer copying world 0 into CPU mj_data when mujoco_warp is present.
    mj_data = getattr(solver, "mj_data", None)
    if mj_data is not None:
        try:
            import mujoco_warp

            get_data_into = getattr(mujoco_warp, "get_data_into", None)
            if get_data_into is not None:
                forces = np.zeros(int(num_envs), dtype=np.float64)
                probe_id = _geom_id(mj_model, probe_geom_name)
                table_id = _geom_id(mj_model, table_geom_name)
                for env_i in range(int(num_envs)):
                    get_data_into(mj_data, mj_model, mjw_data, world_id=env_i)
                    forces[env_i] = _vertical_force_from_contacts(
                        mj_model, mj_data, probe_id, table_id
                    )
                return forces
        except Exception:
            pass
    # Direct field access fallback.
    force_field = getattr(contact, "force", None) or getattr(mjw_data, "efc_force", None)
    if force_field is None or ncon is None:
        return None
    ncon_np = _to_numpy(ncon).reshape(-1)
    force_np = _to_numpy(force_field)
    out = np.zeros(int(num_envs), dtype=np.float64)
    # Layout is backend-specific; use the first normal component as a last resort.
    if force_np.ndim >= 2:
        for env_i in range(min(int(num_envs), force_np.shape[0])):
            count = int(ncon_np[env_i]) if env_i < ncon_np.size else 0
            if count > 0:
                out[env_i] = abs(float(np.asarray(force_np[env_i, 0]).reshape(-1)[0]))
    return out


class SimBackend:
    """Minimal batched simulation interface used by the three demos."""

    name: str
    num_envs: int
    dt: float

    def reset(self, q: np.ndarray) -> None:
        """Set joint positions and zero velocities."""
        raise NotImplementedError

    def step(self, tau: np.ndarray) -> None:
        """Apply joint torques and advance one physics step."""
        raise NotImplementedError

    def get_q(self) -> np.ndarray:
        """Return joint positions ``(N, 6)``."""
        raise NotImplementedError

    def get_qd(self) -> np.ndarray:
        """Return joint velocities ``(N, 6)``."""
        raise NotImplementedError

    def get_ee_pos(self) -> np.ndarray:
        """Return tool-site positions ``(N, 3)``."""
        raise NotImplementedError

    def get_time(self) -> float:
        """Return simulation time of environment 0."""
        raise NotImplementedError

    def read_force(self) -> ForceReading:
        """Return per-env vertical contact force."""
        raise NotImplementedError

    def obstacle_contact_count(self) -> int:
        """Count robot-obstacle contacts across the batch."""
        raise NotImplementedError

    def min_obstacle_clearance(self) -> float:
        """Minimum signed distance from robot geoms to obstacle boxes."""
        raise NotImplementedError

    def newton_handles(self) -> tuple[Any, Any, Any] | None:
        """Return ``(model, solver, state)`` for ViewerGL, or None."""
        return None


class MujocoCpuBackend(SimBackend):
    """Pure MuJoCo CPU backend used on machines without Newton."""

    def __init__(
        self,
        mjcf_path: Path,
        num_envs: int = 1,
        add_ground: bool = True,
    ) -> None:
        import mujoco

        xml_text = resolve_mjcf_with_includes(Path(mjcf_path))
        xml_text = _xml_with_optional_floor(xml_text, add_ground=add_ground)
        self.model = mujoco.MjModel.from_xml_string(xml_text)
        self.datas = [mujoco.MjData(self.model) for _ in range(int(num_envs))]
        self.num_envs = int(num_envs)
        self.dt = float(self.model.opt.timestep)
        self.name = "mujoco"
        self.site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_site")
        )
        self._obstacle_ids = [
            _geom_id(self.model, name) for name in ("obs1", "obs2", "obs3", "obs4")
        ]
        self._obstacle_ids = [gid for gid in self._obstacle_ids if gid >= 0]
        self._robot_geom_ids = self._collect_robot_geoms()

    def _collect_robot_geoms(self) -> list[int]:
        """Collect geom ids that belong to the UR5e bodies."""
        import mujoco

        robot_bodies = {
            "base",
            "shoulder",
            "upper_arm",
            "forearm",
            "wrist_1",
            "wrist_2",
            "wrist_3",
            "tool0",
        }
        ids: list[int] = []
        for gid in range(self.model.ngeom):
            body_id = int(self.model.geom_bodyid[gid])
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name in robot_bodies:
                ids.append(gid)
        return ids

    def reset(self, q: np.ndarray) -> None:
        import mujoco

        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = np.repeat(q_arr.reshape(1, NUM_JOINTS), self.num_envs, axis=0)
        for i, data in enumerate(self.datas):
            data.qpos[:NUM_JOINTS] = q_arr[i]
            data.qvel[:NUM_JOINTS] = 0.0
            data.ctrl[:NUM_JOINTS] = 0.0
            mujoco.mj_forward(self.model, data)

    def step(self, tau: np.ndarray) -> None:
        import mujoco

        tau_arr = np.asarray(tau, dtype=np.float64)
        if tau_arr.ndim == 1:
            tau_arr = np.repeat(tau_arr.reshape(1, NUM_JOINTS), self.num_envs, axis=0)
        for i, data in enumerate(self.datas):
            data.ctrl[:NUM_JOINTS] = np.clip(tau_arr[i], -180.0, 180.0)
            mujoco.mj_step(self.model, data)

    def get_q(self) -> np.ndarray:
        return np.stack([data.qpos[:NUM_JOINTS].copy() for data in self.datas], axis=0)

    def get_qd(self) -> np.ndarray:
        return np.stack([data.qvel[:NUM_JOINTS].copy() for data in self.datas], axis=0)

    def get_ee_pos(self) -> np.ndarray:
        if self.site_id >= 0:
            return np.stack([data.site_xpos[self.site_id].copy() for data in self.datas], axis=0)
        pos, _ = fk_tool0(self.get_q())
        return np.asarray(pos).reshape(self.num_envs, 3)

    def get_time(self) -> float:
        return float(self.datas[0].time)

    def read_force(self) -> ForceReading:
        return read_probe_normal_force(
            solver=self,
            model=self.model,
            data=self.datas,
            num_envs=self.num_envs,
        )

    def obstacle_contact_count(self) -> int:
        count = 0
        obstacle_set = set(self._obstacle_ids)
        robot_set = set(self._robot_geom_ids)
        for data in self.datas:
            for i in range(int(data.ncon)):
                pair = {int(data.contact[i].geom1), int(data.contact[i].geom2)}
                if pair & obstacle_set and pair & robot_set:
                    count += 1
        return count

    def min_obstacle_clearance(self) -> float:
        import mujoco

        if not self._obstacle_ids:
            return float("inf")
        min_dist = float("inf")
        fromto = np.zeros(6, dtype=np.float64)
        for data in self.datas:
            for robot_gid in self._robot_geom_ids:
                for obs_gid in self._obstacle_ids:
                    dist = mujoco.mj_geomDistance(
                        self.model, data, robot_gid, obs_gid, 2.0, fromto
                    )
                    min_dist = min(min_dist, float(dist))
        return min_dist


class NewtonBackend(SimBackend):
    """Newton ``SolverMuJoCo`` backend for the laptop runtime."""

    def __init__(
        self,
        mjcf_path: Path,
        num_envs: int = 1,
        device: str = "cpu",
        use_cpu_solver: bool = False,
        add_ground: bool = True,
        spacing: tuple[float, float, float] = (1.8, 1.8, 0.0),
    ) -> None:
        self.model, self.solver = build_newton_scene(
            mjcf_path,
            num_envs=num_envs,
            spacing=spacing,
            device=device,
            use_cpu_solver=use_cpu_solver,
            add_ground=add_ground,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        contacts_fn = getattr(self.model, "contacts", None)
        self.contacts = contacts_fn() if callable(contacts_fn) else None
        self.num_envs = int(num_envs)
        self.device = device
        self.name = "newton"
        self.dt = 0.002
        opt = getattr(getattr(self.solver, "mj_model", None), "opt", None)
        if opt is not None:
            self.dt = float(opt.timestep)
        self._eval_fk()

    def _eval_fk(self) -> None:
        """Refresh body/site transforms from the current joint state."""
        try:
            import newton

            joint_q = getattr(self.state_0, "joint_q", None)
            joint_qd = getattr(self.state_0, "joint_qd", None)
            if joint_q is not None and joint_qd is not None:
                newton.eval_fk(self.model, joint_q, joint_qd, self.state_0)
        except Exception:
            pass

    def _joint_view(self, attr: str) -> np.ndarray:
        """Read a joint array and reshape to ``(N, 6)``."""
        raw = _to_numpy(getattr(self.state_0, attr)).reshape(-1)
        expected = self.num_envs * NUM_JOINTS
        if raw.size < expected:
            padded = np.zeros(expected, dtype=np.float64)
            padded[: raw.size] = raw
            raw = padded
        return raw[:expected].reshape(self.num_envs, NUM_JOINTS)

    def reset(self, q: np.ndarray) -> None:
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = np.repeat(q_arr.reshape(1, NUM_JOINTS), self.num_envs, axis=0)
        flat = q_arr.reshape(-1)
        joint_q = getattr(self.state_0, "joint_q", None)
        joint_qd = getattr(self.state_0, "joint_qd", None)
        if joint_q is not None and hasattr(joint_q, "assign"):
            joint_q.assign(flat.astype(np.float32))
        if joint_qd is not None and hasattr(joint_qd, "assign"):
            joint_qd.assign(np.zeros_like(flat, dtype=np.float32))
        self._eval_fk()

    def _write_control(self, tau: np.ndarray) -> None:
        """Write torques into whichever Newton control field exists."""
        flat = np.asarray(tau, dtype=np.float32).reshape(-1)
        for attr in ("joint_f", "joint_act", "joint_tau", "tau"):
            field = getattr(self.control, attr, None)
            if field is not None and hasattr(field, "assign"):
                field.assign(flat)
                return
        mj_data = getattr(self.solver, "mj_data", None)
        if mj_data is not None and hasattr(mj_data, "ctrl"):
            mj_data.ctrl[: flat.size] = flat

    def step(self, tau: np.ndarray) -> None:
        self._write_control(tau)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._eval_fk()

    def get_q(self) -> np.ndarray:
        return self._joint_view("joint_q")

    def get_qd(self) -> np.ndarray:
        return self._joint_view("joint_qd")

    def get_ee_pos(self) -> np.ndarray:
        pos, _ = fk_tool0(self.get_q())
        return np.asarray(pos, dtype=np.float64).reshape(self.num_envs, 3)

    def get_time(self) -> float:
        return float(getattr(self.state_0, "time", 0.0) or 0.0)

    def read_force(self) -> ForceReading:
        return read_probe_normal_force(
            solver=self.solver,
            model=getattr(self.solver, "mj_model", None),
            data=getattr(self.solver, "mj_data", None),
            num_envs=self.num_envs,
        )

    def obstacle_contact_count(self) -> int:
        mj_model = getattr(self.solver, "mj_model", None)
        mj_data = getattr(self.solver, "mj_data", None)
        if mj_model is None or mj_data is None:
            return 0
        helper = MujocoCpuBackend.__new__(MujocoCpuBackend)
        helper.model = mj_model
        helper.datas = [mj_data]
        helper._obstacle_ids = [
            gid
            for gid in (_geom_id(mj_model, n) for n in ("obs1", "obs2", "obs3", "obs4"))
            if gid >= 0
        ]
        helper._robot_geom_ids = []
        import mujoco

        robot_bodies = {
            "base",
            "shoulder",
            "upper_arm",
            "forearm",
            "wrist_1",
            "wrist_2",
            "wrist_3",
            "tool0",
        }
        for gid in range(mj_model.ngeom):
            body_id = int(mj_model.geom_bodyid[gid])
            body_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name in robot_bodies:
                helper._robot_geom_ids.append(gid)
        return MujocoCpuBackend.obstacle_contact_count(helper)

    def min_obstacle_clearance(self) -> float:
        mj_model = getattr(self.solver, "mj_model", None)
        mj_data = getattr(self.solver, "mj_data", None)
        if mj_model is None or mj_data is None:
            return float("nan")
        helper = MujocoCpuBackend.__new__(MujocoCpuBackend)
        helper.model = mj_model
        helper.datas = [mj_data]
        helper._obstacle_ids = [
            gid
            for gid in (_geom_id(mj_model, n) for n in ("obs1", "obs2", "obs3", "obs4"))
            if gid >= 0
        ]
        helper._robot_geom_ids = []
        import mujoco

        for gid in range(mj_model.ngeom):
            body_id = int(mj_model.geom_bodyid[gid])
            body_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name in {
                "base",
                "shoulder",
                "upper_arm",
                "forearm",
                "wrist_1",
                "wrist_2",
                "wrist_3",
                "tool0",
            }:
                helper._robot_geom_ids.append(gid)
        return MujocoCpuBackend.min_obstacle_clearance(helper)

    def newton_handles(self) -> tuple[Any, Any, Any] | None:
        return self.model, self.solver, self.state_0


def make_backend(
    mjcf_path: Path,
    backend: str = "auto",
    device: str = "auto",
    num_envs: int = 1,
    add_ground: bool = True,
    spacing: tuple[float, float, float] = (1.8, 1.8, 0.0),
) -> SimBackend:
    """Construct the requested simulation backend.

    ``use_mujoco_cpu`` is enabled automatically when the resolved device is CPU.
    """
    resolved_backend = resolve_backend(backend)
    resolved_device = resolve_device(device)
    if resolved_backend == "newton":
        return NewtonBackend(
            mjcf_path,
            num_envs=num_envs,
            device=resolved_device,
            use_cpu_solver=(resolved_device == "cpu"),
            add_ground=add_ground,
            spacing=spacing,
        )
    return MujocoCpuBackend(mjcf_path, num_envs=num_envs, add_ground=add_ground)


def default_home_batch(num_envs: int) -> np.ndarray:
    """Return ``Q_HOME`` repeated for each environment."""
    return np.repeat(Q_HOME.reshape(1, NUM_JOINTS), int(num_envs), axis=0)


@dataclass
class DemoPaths:
    """Canonical model paths for the ported labs."""

    ur5e: Path = field(default_factory=lambda: MODELS_DIR / "ur5e.xml")
    ur5e_probe: Path = field(default_factory=lambda: MODELS_DIR / "ur5e_probe.xml")
    scene_table: Path = field(default_factory=lambda: MODELS_DIR / "scene_table.xml")
    scene_obstacles: Path = field(default_factory=lambda: MODELS_DIR / "scene_obstacles.xml")
