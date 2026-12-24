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
DEFAULT_SPACING = (1.4, 1.4, 0.0)

_PLANE_TAGS = {"plane"}
ROBOT_BODIES = (
    "base",
    "shoulder",
    "upper_arm",
    "forearm",
    "wrist_1",
    "wrist_2",
    "wrist_3",
    "tool0",
)
OBSTACLE_GEOMS = ("obs1", "obs2", "obs3", "obs4")


def resolve_device(requested: str = "auto") -> str:
    """Pick ``cuda`` or ``cpu``.

    ``cuda`` raises when Warp cannot allocate on the GPU. ``auto`` falls back
    to ``cpu`` only after the CUDA probe fails.

    Args:
        requested: ``auto``, ``cuda``, or ``cpu``.

    Returns:
        Resolved device string.
    """
    requested = (requested or "auto").lower()
    if requested == "cpu":
        return "cpu"
    cuda_ok = False
    probe_error = "Warp CUDA is unavailable"
    try:
        import warp as wp

        if bool(getattr(wp, "is_cuda_available", lambda: False)()):
            try:
                probe = wp.zeros(1, device="cuda")
                del probe
                cuda_ok = True
            except Exception as exc:
                probe_error = f"CUDA allocation failed: {exc}"
        else:
            probe_error = "warp.is_cuda_available() is false"
    except Exception as exc:
        probe_error = f"Warp import failed: {exc}"
    if requested == "cuda":
        if not cuda_ok:
            raise RuntimeError(f"CUDA device requested but unavailable ({probe_error})")
        return "cuda"
    return "cuda" if cuda_ok else "cpu"


def newton_available() -> bool:
    """Return True if the Newton package can be imported."""
    try:
        import newton  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_backend(requested: str = "auto") -> str:
    """Resolve ``auto|newton|mujoco`` to a concrete backend name.

    An explicit ``newton`` request raises when the package is missing or fails
    to import. ``auto`` falls back to MuJoCo only when Newton is not installed.
    """
    requested = (requested or "auto").lower()
    if requested == "mujoco":
        return "mujoco"
    if requested == "newton":
        try:
            import newton  # noqa: F401
        except Exception as exc:
            raise RuntimeError(f"Newton backend requested but import failed: {exc}") from exc
        return "newton"
    try:
        import newton  # noqa: F401
    except ImportError:
        print("Newton is not installed; auto backend is using MuJoCo CPU.")
        return "mujoco"
    except Exception as exc:
        raise RuntimeError(f"Newton import failed during auto backend selection: {exc}") from exc
    return "newton"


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


def _merge_default_block(parent_default: ET.Element, included_default: ET.Element) -> None:
    """Merge an included ``<default>`` tree into the parent default block."""
    for child in list(included_default):
        match = None
        for existing in list(parent_default):
            if existing.tag == child.tag and existing.get("class") == child.get("class"):
                match = existing
                break
        if match is None:
            parent_default.append(child)
            continue
        for key, value in child.attrib.items():
            if key in match.attrib and match.attrib[key] != value:
                raise ValueError(
                    f"Conflicting MJCF default {child.tag}.{key}: "
                    f"{match.attrib[key]!r} vs {value!r}"
                )
            match.set(key, value)
        if list(child):
            _merge_default_block(match, child)


def _merge_included_root(parent: ET.Element, included: ET.Element) -> None:
    """Merge an included MJCF ``<mujoco>`` tree into ``parent``."""
    singleton_tags = {"compiler", "option", "size", "statistic", "visual"}
    parent_tags = {child.tag for child in list(parent)}
    insert_at = 0
    for child in list(included):
        if child.tag == "default":
            parent_default = parent.find("default")
            if parent_default is None:
                parent.insert(insert_at, child)
                insert_at += 1
            else:
                _merge_default_block(parent_default, child)
            continue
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


def parse_mjcf_option(xml_text: str) -> tuple[float, str | None]:
    """Read ``timestep`` and ``integrator`` from an MJCF ``<option>`` tag.

    Args:
        xml_text: Self-contained MJCF.

    Returns:
        ``(timestep, integrator_or_none)``.
    """
    root = ET.fromstring(xml_text)
    option = root.find("option")
    timestep = 0.002
    integrator = None
    if option is not None:
        if option.get("timestep"):
            timestep = float(option.get("timestep"))
        integrator = option.get("integrator")
    if timestep <= 0.0:
        raise ValueError(f"MJCF timestep must be positive, got {timestep}")
    return timestep, integrator


def _xml_with_optional_floor(xml_text: str, add_ground: bool) -> str:
    """Ensure a CPU MuJoCo scene has a floor plane when requested."""
    root = ET.fromstring(xml_text)
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    has_plane = any(_is_plane_geom(child) for child in list(worldbody))
    if add_ground and not has_plane:
        plane = ET.Element(
            "geom",
            {"name": "floor", "type": "plane", "size": "2 2 0.1", "rgba": "0.92 0.92 0.92 1"},
        )
        worldbody.insert(0, plane)
    if not add_ground:
        strip_plane_geoms(root)
    return ET.tostring(root, encoding="unicode")


def label_matches(candidate: str | None, wanted: str) -> bool:
    """Return True if a MuJoCo/Newton label is ``wanted`` or ``wanted_<index>``.

    Newton prefixes labels with a path and may append ``_<geom index>``, for
    example ``world/robot/probe_tip_13``.
    """
    if not candidate:
        return False
    leaf = str(candidate).split("/")[-1]
    if leaf == wanted or candidate == wanted:
        return True
    prefix = f"{wanted}_"
    if leaf.startswith(prefix) and leaf[len(prefix) :].isdigit():
        return True
    return False


_NON_ROBOT_GEOM_LEAVES = ("table", "floor", "ground_plane", "obs")


def robot_body_matches(candidate: str | None) -> bool:
    """Return True if a body label belongs to the primitive UR5e chain.

    Newton MuJoCo body names are underscore-joined paths, for example
    ``ur5e_port_scene_obstacles_worldbody_base_shoulder_upper_arm``.
    """
    if not candidate:
        return False
    text = str(candidate)
    for body in ROBOT_BODIES:
        if label_matches(text, body):
            return True
        if text == body or text.endswith("_" + body):
            return True
    return False


def robot_geom_matches(geom_name: str | None, body_name: str | None) -> bool:
    """Return True if a geom belongs to a UR5e body and is not scene geometry."""
    if geom_name:
        leaf = str(geom_name).split("/")[-1]
        if leaf == "table_top" or leaf.startswith(_NON_ROBOT_GEOM_LEAVES) or leaf.startswith("obs"):
            return False
        for segment in str(geom_name).split("/"):
            if robot_body_matches(segment):
                return True
            for body in ROBOT_BODIES:
                if segment == f"{body}_geom" or segment.startswith(f"{body}_geom_"):
                    return True
        if label_matches(geom_name, "probe_tip") or label_matches(geom_name, "tool0_geom"):
            return True
    return robot_body_matches(body_name)


def resolve_named_id(mj_model: Any, obj_type: Any, name: str) -> int:
    """Resolve a geom, body, or site id by exact name or unique Newton suffix.

    Raises:
        RuntimeError: If the name is missing or matches more than one object.
    """
    import mujoco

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
    matches: list[int] = []
    for index in range(counts[obj_type]):
        label = mujoco.mj_id2name(mj_model, obj_type, index)
        if label_matches(label, name):
            matches.append(index)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RuntimeError(f"MuJoCo object {name!r} was not found")
    raise RuntimeError(f"MuJoCo object {name!r} matched multiple ids: {matches}")


def build_newton_scene(
    mjcf_path: Path,
    num_envs: int = 1,
    spacing: tuple[float, float, float] = DEFAULT_SPACING,
    device: str = "cpu",
    use_cpu_solver: bool = False,
    add_ground: bool = True,
    njmax: int | None = None,
    nconmax: int | None = None,
) -> tuple[Any, Any]:
    """Build a Newton model and ``SolverMuJoCo`` from a local MJCF file.

    Robot MJCFs omit the floor. The ground plane is added once on the root
    builder so ``replicate`` does not stamp overlapping world planes.
    ``copy_count`` is the Newton 1.9 keyword and is left unchanged.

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

    if use_cpu_solver and int(num_envs) > 1:
        raise RuntimeError(
            "Newton's native CPU MuJoCo solver supports only single-world models; "
            f"got num_envs={num_envs}"
        )

    xml_text = resolve_mjcf_with_includes(Path(mjcf_path))
    _timestep, integrator = parse_mjcf_option(xml_text)
    root = ET.fromstring(xml_text)
    strip_plane_geoms(root)
    xml_text = ET.tostring(root, encoding="unicode")

    robot = newton.ModelBuilder()
    register = getattr(SolverMuJoCo, "register_custom_attributes", None)
    if callable(register):
        register(robot)
    add_kwargs = dict(
        parse_sites=True,
        parse_visuals=True,
        parse_mujoco_options=True,
        up_axis=newton.Axis.Z,
        collapse_fixed_joints=False,
        enable_self_collisions=True,
        force_show_colliders=True,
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

    # separate_worlds is deprecated in Newton 1.9; omit it.
    solver_kwargs: dict[str, Any] = dict(
        use_mujoco_cpu=bool(use_cpu_solver),
        use_mujoco_contacts=True,
        include_sites=True,
    )
    if integrator:
        solver_kwargs["integrator"] = integrator
    if njmax is not None:
        solver_kwargs["njmax"] = int(njmax)
    if nconmax is not None:
        solver_kwargs["nconmax"] = int(nconmax)
    solver = SolverMuJoCo(model, **solver_kwargs)
    if device.startswith("cuda") and bool(getattr(solver, "use_mujoco_cpu", False)):
        raise RuntimeError("CUDA run built a CPU MuJoCo solver")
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


def _contact_geom_pair(
    mj_data: Any,
    index: int,
    contact_geoms: list[tuple[int, int]] | None,
) -> tuple[int, int]:
    """Return the geom pair for one contact, preferring Warp ids when given."""
    if contact_geoms is not None:
        if index >= len(contact_geoms):
            raise RuntimeError("contact_geoms is shorter than the host contact list")
        g1, g2 = contact_geoms[index]
        return int(g1), int(g2)
    contact = mj_data.contact[index]
    return int(contact.geom1), int(contact.geom2)


def _vertical_force_from_contacts(
    mj_model: Any,
    mj_data: Any,
    probe_id: int,
    table_id: int,
    contact_geoms: list[tuple[int, int]] | None = None,
) -> float:
    """Return signed world-Z force on the probe from probe/table contacts.

    Positive means the table pushes the probe upward. The sign is preserved.
    Speculative contacts with ``dist > 0`` are ignored.
    """
    import mujoco

    if probe_id < 0 or table_id < 0:
        raise RuntimeError("Probe and table geom ids must be resolved before reading force")
    total = 0.0
    ncon = int(getattr(mj_data, "ncon", 0))
    if contact_geoms is not None and len(contact_geoms) != ncon:
        raise RuntimeError(
            f"contact_geoms length {len(contact_geoms)} != mj_data.ncon {ncon}"
        )
    for i in range(ncon):
        contact = mj_data.contact[i]
        if float(contact.dist) > 0.0:
            continue
        g1, g2 = _contact_geom_pair(mj_data, i, contact_geoms)
        if {g1, g2} != {probe_id, table_id}:
            continue
        wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(mj_model, mj_data, i, wrench)
        normal = np.asarray(contact.frame[:3], dtype=np.float64)
        # mj_contactForce is the force on geom2 along the contact frame.
        force_on_geom2 = float(wrench[0]) * normal
        force_on_probe = force_on_geom2 if g2 == probe_id else -force_on_geom2
        total += float(force_on_probe[2])
    return total


def read_cpu_probe_force(
    mj_model: Any,
    mj_data: Any,
    probe_geom_name: str = "probe_tip",
    table_geom_name: str = "table_top",
    contact_geoms: list[tuple[int, int]] | None = None,
) -> float:
    """Read signed probe force from one CPU ``MjData``. Missing names raise."""
    import mujoco

    probe_id = resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, probe_geom_name)
    table_id = resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, table_geom_name)
    return _vertical_force_from_contacts(
        mj_model, mj_data, probe_id, table_id, contact_geoms=contact_geoms
    )


def _warp_contact_type() -> Any:
    """Return ``mujoco_warp`` ``ContactType`` from the public or 4.1.0 private module."""
    import mujoco_warp

    contact_type = getattr(getattr(mujoco_warp, "types", None), "ContactType", None)
    if contact_type is None:
        try:
            from mujoco_warp._src.types import ContactType as contact_type
        except Exception as exc:
            raise RuntimeError(
                "mujoco_warp ContactType is missing from mujoco_warp.types and mujoco_warp._src.types"
            ) from exc
    if contact_type is None:
        raise RuntimeError(
            "mujoco_warp ContactType is missing from mujoco_warp.types and mujoco_warp._src.types"
        )
    return contact_type


def warp_contact_geoms(mjw_data: Any, world_id: int, ncon: int) -> list[tuple[int, int]]:
    """Read exported contact geom pairs for one world from ``mjw_data``.

    ``mujoco_warp.get_data_into`` 4.1.0 can write the wrong ``geom1``/``geom2``
    into host ``mj_data`` while leaving distance and force intact. The Warp
    contact arrays keep the true pair ids.
    """
    import mujoco_warp

    nacon = min(int(mjw_data.nacon.numpy()[0]), int(mjw_data.naconmax))
    worldid = np.asarray(mjw_data.contact.worldid.numpy()[:nacon])
    ctype = np.asarray(mjw_data.contact.type.numpy()[:nacon])
    contact_type = _warp_contact_type()
    exported = int(contact_type.CONSTRAINT) | int(contact_type.PASSIVE)
    mask = (worldid == int(world_id)) & ((ctype & exported) != 0)
    geoms = np.asarray(mjw_data.contact.geom.numpy()[:nacon])[mask]
    contact_geoms = [(int(pair[0]), int(pair[1])) for pair in geoms]
    if len(contact_geoms) != int(ncon):
        raise RuntimeError(
            f"Warp contact geom count {len(contact_geoms)} != mj_data.ncon {int(ncon)}"
        )
    return contact_geoms


def sync_newton_world(
    solver: Any, world_id: int, joint_q: np.ndarray
) -> tuple[Any, list[tuple[int, int]] | None]:
    """Copy one Newton world into host ``mj_data`` and verify the pose is fresh.

    Args:
        solver: ``SolverMuJoCo`` instance.
        world_id: World index.
        joint_q: Expected joint positions for that world, shape ``(6,)``.

    Returns:
        ``(mj_data, contact_geoms)``. ``contact_geoms`` is ``None`` on the CPU
        solver and the true Warp geom pairs on GPU.
    """
    mj_model = getattr(solver, "mj_model", None)
    mj_data = getattr(solver, "mj_data", None)
    mjw_data = getattr(solver, "mjw_data", None)
    if mj_model is None or mj_data is None:
        raise RuntimeError("Newton solver does not expose mj_model/mj_data")
    use_cpu = bool(getattr(solver, "use_mujoco_cpu", False))
    contact_geoms: list[tuple[int, int]] | None = None
    if not use_cpu:
        if mjw_data is None:
            raise RuntimeError("GPU SolverMuJoCo is missing mjw_data")
        try:
            import mujoco_warp
        except Exception as exc:
            raise RuntimeError(f"mujoco_warp is required to sync GPU contacts: {exc}") from exc
        get_data_into = getattr(mujoco_warp, "get_data_into", None)
        if get_data_into is None:
            raise RuntimeError("mujoco_warp.get_data_into is missing")
        get_data_into(mj_data, mj_model, mjw_data, world_id=int(world_id))
        contact_geoms = warp_contact_geoms(mjw_data, world_id, int(mj_data.ncon))
    q_host = np.asarray(mj_data.qpos[:NUM_JOINTS], dtype=np.float64)
    q_ref = np.asarray(joint_q, dtype=np.float64).reshape(NUM_JOINTS)
    if float(np.max(np.abs(q_host - q_ref))) > 2e-3:
        raise RuntimeError(
            "Newton contact data is stale: "
            f"mj_data.qpos={q_host.tolist()} joint_q={q_ref.tolist()}"
        )
    return mj_data, contact_geoms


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
        """Return tool-site positions ``(N, 3)`` in each robot's local frame."""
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

    def support_contact_counts(self) -> dict[str, int]:
        """Count table and floor contacts. Default is unused."""
        return {"table": 0, "floor": 0}

    def newton_handles(self) -> tuple[Any, Any, Any] | None:
        """Return ``(model, solver, state)`` for ViewerGL, or None."""
        return None


def _robot_and_obstacle_ids(mj_model: Any, require_obstacles: bool) -> tuple[list[int], list[int]]:
    """Collect robot geom ids and obstacle geom ids from a MuJoCo model."""
    import mujoco

    robot_ids: list[int] = []
    for gid in range(int(mj_model.ngeom)):
        body_id = int(mj_model.geom_bodyid[gid])
        body_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        geom_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if robot_geom_matches(geom_name, body_name):
            robot_ids.append(gid)
    if not robot_ids:
        raise RuntimeError("No UR5e geoms were found on the MuJoCo model")
    obstacle_ids: list[int] = []
    if require_obstacles:
        for name in OBSTACLE_GEOMS:
            obstacle_ids.append(resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name))
    return robot_ids, obstacle_ids


def _count_pair_contacts(
    mj_data: Any,
    left: set[int],
    right: set[int],
    contact_geoms: list[tuple[int, int]] | None = None,
) -> int:
    """Count active contacts whose geoms touch both sets.

    Speculative contacts with ``dist > 0`` are ignored. Newton ``geom_gap``
    can report those before the geoms actually touch.
    """
    count = 0
    ncon = int(mj_data.ncon)
    if contact_geoms is not None and len(contact_geoms) != ncon:
        raise RuntimeError(f"contact_geoms length {len(contact_geoms)} != mj_data.ncon {ncon}")
    for i in range(ncon):
        if float(mj_data.contact[i].dist) > 0.0:
            continue
        g1, g2 = _contact_geom_pair(mj_data, i, contact_geoms)
        pair = {g1, g2}
        if pair & left and pair & right:
            count += 1
    return count


def _min_geom_distance(mj_model: Any, mj_data: Any, robot_ids: list[int], obstacle_ids: list[int]) -> float:
    """Minimum distance between robot geoms and obstacle geoms."""
    import mujoco

    if not obstacle_ids or not robot_ids:
        raise RuntimeError("Clearance query needs both robot and obstacle geoms")
    min_dist = float("inf")
    fromto = np.zeros(6, dtype=np.float64)
    for robot_gid in robot_ids:
        for obs_gid in obstacle_ids:
            dist = mujoco.mj_geomDistance(mj_model, mj_data, robot_gid, obs_gid, 2.0, fromto)
            min_dist = min(min_dist, float(dist))
    return min_dist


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
        self.dt, _integrator = parse_mjcf_option(xml_text)
        xml_text = _xml_with_optional_floor(xml_text, add_ground=add_ground)
        self.model = mujoco.MjModel.from_xml_string(xml_text)
        self.model.opt.timestep = self.dt
        self.datas = [mujoco.MjData(self.model) for _ in range(int(num_envs))]
        self.num_envs = int(num_envs)
        self.name = "mujoco"
        self.site_id = resolve_named_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_site")
        self._has_obstacles = any(
            label_matches(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid), name)
            for gid in range(self.model.ngeom)
            for name in OBSTACLE_GEOMS
        )
        self._robot_geom_ids, self._obstacle_ids = _robot_and_obstacle_ids(
            self.model, require_obstacles=self._has_obstacles
        )
        self._table_ids = self._optional_geom_ids("table_top")
        self._floor_ids = [
            gid
            for gid in range(self.model.ngeom)
            if int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        ]
        self._time = 0.0

    def _optional_geom_ids(self, name: str) -> list[int]:
        """Return a geom id list, or empty when the scene has no such geom."""
        import mujoco

        try:
            return [resolve_named_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)]
        except RuntimeError:
            return []

    def reset(self, q: np.ndarray) -> None:
        import mujoco

        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = np.repeat(q_arr.reshape(1, NUM_JOINTS), self.num_envs, axis=0)
        if q_arr.shape != (self.num_envs, NUM_JOINTS):
            raise ValueError(f"reset expected q shape {(self.num_envs, NUM_JOINTS)}, got {q_arr.shape}")
        for i, data in enumerate(self.datas):
            data.qpos[:NUM_JOINTS] = q_arr[i]
            data.qvel[:NUM_JOINTS] = 0.0
            data.ctrl[:NUM_JOINTS] = 0.0
            data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(self.model, data)
        self._time = 0.0

    def step(self, tau: np.ndarray) -> None:
        import mujoco

        tau_arr = np.asarray(tau, dtype=np.float64)
        if tau_arr.ndim == 1:
            tau_arr = np.repeat(tau_arr.reshape(1, NUM_JOINTS), self.num_envs, axis=0)
        for i, data in enumerate(self.datas):
            data.ctrl[:NUM_JOINTS] = np.clip(tau_arr[i], -180.0, 180.0)
            mujoco.mj_step(self.model, data)
        self._time += self.dt

    def get_q(self) -> np.ndarray:
        return np.stack([data.qpos[:NUM_JOINTS].copy() for data in self.datas], axis=0)

    def get_qd(self) -> np.ndarray:
        return np.stack([data.qvel[:NUM_JOINTS].copy() for data in self.datas], axis=0)

    def get_ee_pos(self) -> np.ndarray:
        return np.stack([data.site_xpos[self.site_id].copy() for data in self.datas], axis=0)

    def get_time(self) -> float:
        return float(self._time)

    def read_force(self) -> ForceReading:
        forces = np.zeros(self.num_envs, dtype=np.float64)
        for i, data in enumerate(self.datas):
            forces[i] = read_cpu_probe_force(self.model, data)
        return ForceReading(forces, "mj_contactForce", True)

    def obstacle_contact_count(self) -> int:
        if not self._obstacle_ids:
            raise RuntimeError("Obstacle contact query requested on a scene without obstacles")
        count = 0
        obstacle_set = set(self._obstacle_ids)
        robot_set = set(self._robot_geom_ids)
        for data in self.datas:
            count += _count_pair_contacts(data, robot_set, obstacle_set)
        return count

    def min_obstacle_clearance(self) -> float:
        if not self._obstacle_ids:
            raise RuntimeError("Obstacle clearance query requested on a scene without obstacles")
        min_dist = float("inf")
        for data in self.datas:
            min_dist = min(
                min_dist,
                _min_geom_distance(self.model, data, self._robot_geom_ids, self._obstacle_ids),
            )
        return min_dist

    def support_contact_counts(self) -> dict[str, int]:
        """Count robot contacts against the table and the floor."""
        robot_set = set(self._robot_geom_ids)
        table = 0
        floor = 0
        for data in self.datas:
            table += _count_pair_contacts(data, robot_set, set(self._table_ids))
            floor += _count_pair_contacts(data, robot_set, set(self._floor_ids))
        return {"table": table, "floor": floor}


class NewtonBackend(SimBackend):
    """Newton ``SolverMuJoCo`` backend for the laptop runtime."""

    def __init__(
        self,
        mjcf_path: Path,
        num_envs: int = 1,
        device: str = "cpu",
        use_cpu_solver: bool = False,
        add_ground: bool = True,
        spacing: tuple[float, float, float] = DEFAULT_SPACING,
    ) -> None:
        xml_text = resolve_mjcf_with_includes(Path(mjcf_path))
        self.dt, self.integrator = parse_mjcf_option(xml_text)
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
        # SolverMuJoCo uses its own MuJoCo contacts; a Newton Contacts buffer is unused.
        self.contacts = None
        self.num_envs = int(num_envs)
        self.device = device
        self.name = "newton"
        self.spacing = spacing
        self._time = 0.0
        self._stepped = False
        mj_model = getattr(self.solver, "mj_model", None)
        self.sensor_count = int(getattr(mj_model, "nsensor", 0) or 0)
        # Newton may leave the compiled model at its 0.002 s default. The
        # control loop uses the MJCF timestep, and each solver.step writes
        # that same dt back onto the model.
        self._align_solver_timestep()
        self.reset(default_home_batch(self.num_envs))

    def _align_solver_timestep(self) -> None:
        """Write the MJCF timestep onto the solver model when it is exposed."""
        mj_model = getattr(self.solver, "mj_model", None)
        if mj_model is not None:
            mj_model.opt.timestep = float(self.dt)
        mjw_model = getattr(self.solver, "mjw_model", None)
        timestep = getattr(getattr(mjw_model, "opt", None), "timestep", None)
        if timestep is not None and hasattr(timestep, "fill_"):
            timestep.fill_(float(self.dt))

    def _eval_fk(self) -> None:
        """Refresh body transforms from the current joint state."""
        import newton

        joint_q = getattr(self.state_0, "joint_q", None)
        joint_qd = getattr(self.state_0, "joint_qd", None)
        if joint_q is None or joint_qd is None:
            raise RuntimeError("Newton state is missing joint_q or joint_qd")
        newton.eval_fk(self.model, joint_q, joint_qd, self.state_0)

    def _joint_view(self, attr: str) -> np.ndarray:
        """Read a joint array and reshape to ``(N, 6)``."""
        raw = _to_numpy(getattr(self.state_0, attr)).reshape(-1)
        expected = self.num_envs * NUM_JOINTS
        if raw.size != expected:
            raise RuntimeError(
                f"Newton {attr} size {raw.size} != expected {expected} for {self.num_envs} envs"
            )
        return raw.reshape(self.num_envs, NUM_JOINTS)

    def reset(self, q: np.ndarray) -> None:
        """Clear solver warm-start, then write ``q`` and zero velocity."""
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = np.repeat(q_arr.reshape(1, NUM_JOINTS), self.num_envs, axis=0)
        if q_arr.shape != (self.num_envs, NUM_JOINTS):
            raise ValueError(f"reset expected q shape {(self.num_envs, NUM_JOINTS)}, got {q_arr.shape}")
        reset_fn = getattr(self.solver, "reset", None)
        if callable(reset_fn):
            reset_fn(self.state_0)
        flat = q_arr.reshape(-1).astype(np.float32)
        joint_q = getattr(self.state_0, "joint_q", None)
        joint_qd = getattr(self.state_0, "joint_qd", None)
        if joint_q is None or not hasattr(joint_q, "assign"):
            raise RuntimeError("Newton state.joint_q cannot be assigned")
        if joint_qd is None or not hasattr(joint_qd, "assign"):
            raise RuntimeError("Newton state.joint_qd cannot be assigned")
        joint_q.assign(flat)
        joint_qd.assign(np.zeros_like(flat))
        self._eval_fk()
        self._time = 0.0
        self._stepped = False
        # Push the reset pose into MuJoCo buffers with a zero-length sync step.
        # Newton 1.9 accepts dt=0 when speculative contacts are off; the next
        # real step writes the model timestep back onto the solver.
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, 0.0)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._eval_fk()
        self._align_solver_timestep()

    def _write_control(self, tau: np.ndarray) -> None:
        """Write torques into ``control.joint_f``. Missing fields raise."""
        flat = np.asarray(tau, dtype=np.float32).reshape(-1)
        expected = self.num_envs * NUM_JOINTS
        if flat.size != expected:
            raise RuntimeError(f"Torque vector size {flat.size} != {expected}")
        field = getattr(self.control, "joint_f", None)
        if field is None or not hasattr(field, "assign"):
            raise RuntimeError("Newton control.joint_f is missing; refusing stale mj_data.ctrl fallback")
        field.assign(flat)

    def step(self, tau: np.ndarray) -> None:
        self._write_control(tau)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._time += self.dt
        self._stepped = True

    def get_q(self) -> np.ndarray:
        return self._joint_view("joint_q")

    def get_qd(self) -> np.ndarray:
        return self._joint_view("joint_qd")

    def _body_positions(self) -> np.ndarray:
        """Return Newton body positions as ``(nbody, 3)``."""
        body_q = getattr(self.state_0, "body_q", None)
        if body_q is None:
            raise RuntimeError("Newton state.body_q is missing")
        raw = _to_numpy(body_q)
        if raw.ndim == 2 and raw.shape[1] >= 3:
            return np.asarray(raw[:, :3], dtype=np.float64)
        flat = raw.reshape(-1)
        if flat.size % 7 != 0:
            raise RuntimeError(f"Unexpected body_q size {flat.size}")
        return flat.reshape(-1, 7)[:, :3]

    def _tool_body_indices(self) -> list[int]:
        """Body indices of ``tool0`` in each world, in world order."""
        labels = getattr(self.model, "body_label", None)
        if labels is None:
            labels = getattr(self.model, "body_name", None)
        if labels is None:
            raise RuntimeError("Newton model has no body labels for tool0 lookup")
        matches = [i for i, label in enumerate(list(labels)) if label_matches(str(label), "tool0")]
        if len(matches) != self.num_envs:
            raise RuntimeError(
                f"Expected {self.num_envs} tool0 bodies, found {len(matches)}: {matches}"
            )
        return matches

    def get_ee_pos(self) -> np.ndarray:
        """Return tool positions with each world's base offset removed."""
        positions = self._body_positions()
        tool_ids = self._tool_body_indices()
        labels = list(getattr(self.model, "body_label", None) or getattr(self.model, "body_name"))
        base_ids = [i for i, label in enumerate(labels) if label_matches(str(label), "base")]
        if len(base_ids) != self.num_envs:
            raise RuntimeError(f"Expected {self.num_envs} base bodies, found {len(base_ids)}")
        ee = np.zeros((self.num_envs, 3), dtype=np.float64)
        for env_i, (tool_id, base_id) in enumerate(zip(tool_ids, base_ids)):
            ee[env_i] = positions[tool_id] - positions[base_id]
        return ee

    def get_time(self) -> float:
        return float(self._time)

    def _for_each_world(self) -> Any:
        """Yield synced world data and the true contact geom pairs."""
        mj_model = getattr(self.solver, "mj_model", None)
        if mj_model is None:
            raise RuntimeError("Newton solver is missing mj_model")
        q = self.get_q()
        for env_i in range(self.num_envs):
            mj_data, contact_geoms = sync_newton_world(self.solver, env_i, q[env_i])
            yield env_i, mj_model, mj_data, contact_geoms

    def read_force(self) -> ForceReading:
        forces = np.zeros(self.num_envs, dtype=np.float64)
        for env_i, mj_model, mj_data, contact_geoms in self._for_each_world():
            forces[env_i] = read_cpu_probe_force(mj_model, mj_data, contact_geoms=contact_geoms)
        source = "mj_contactForce" if bool(getattr(self.solver, "use_mujoco_cpu", False)) else "mjw_data"
        return ForceReading(forces, source, True)

    def obstacle_contact_count(self) -> int:
        count = 0
        for _env_i, mj_model, mj_data, contact_geoms in self._for_each_world():
            robot_ids, obstacle_ids = _robot_and_obstacle_ids(mj_model, require_obstacles=True)
            count += _count_pair_contacts(
                mj_data, set(robot_ids), set(obstacle_ids), contact_geoms=contact_geoms
            )
        return count

    def min_obstacle_clearance(self) -> float:
        min_dist = float("inf")
        for _env_i, mj_model, mj_data, _contact_geoms in self._for_each_world():
            robot_ids, obstacle_ids = _robot_and_obstacle_ids(mj_model, require_obstacles=True)
            min_dist = min(min_dist, _min_geom_distance(mj_model, mj_data, robot_ids, obstacle_ids))
        if not np.isfinite(min_dist):
            raise RuntimeError("Obstacle clearance was not finite")
        return min_dist

    def support_contact_counts(self) -> dict[str, int]:
        import mujoco

        table = 0
        floor = 0
        for _env_i, mj_model, mj_data, contact_geoms in self._for_each_world():
            robot_ids, _obstacle_ids = _robot_and_obstacle_ids(mj_model, require_obstacles=False)
            table_ids: set[int] = set()
            try:
                table_ids.add(resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"))
            except RuntimeError:
                table_ids = set()
            floor_ids = {
                gid
                for gid in range(int(mj_model.ngeom))
                if int(mj_model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
            }
            table += _count_pair_contacts(
                mj_data, set(robot_ids), table_ids, contact_geoms=contact_geoms
            )
            floor += _count_pair_contacts(
                mj_data, set(robot_ids), floor_ids, contact_geoms=contact_geoms
            )
        return {"table": table, "floor": floor}

    def newton_handles(self) -> tuple[Any, Any, Any] | None:
        return self.model, self.solver, self.state_0


def make_backend(
    mjcf_path: Path,
    backend: str = "auto",
    device: str = "auto",
    num_envs: int = 1,
    add_ground: bool = True,
    spacing: tuple[float, float, float] = DEFAULT_SPACING,
) -> SimBackend:
    """Construct the requested simulation backend.

    Explicit Newton or CUDA requests raise on failure. ``auto`` may use the
    MuJoCo CPU backend when Newton is absent, or when the Newton CPU solver
    cannot run more than one world.
    """
    requested_backend = (backend or "auto").lower()
    requested_device = (device or "auto").lower()
    resolved_backend = resolve_backend(requested_backend)
    resolved_device = resolve_device(requested_device)
    if resolved_backend == "newton" and resolved_device == "cpu" and int(num_envs) > 1:
        if requested_backend == "newton":
            raise RuntimeError(
                "Newton CPU solver supports only one world. "
                "Use --backend mujoco for multi-env CPU runs, or --device cuda."
            )
        print(
            "Newton CPU solver is single-world; "
            f"auto backend is using MuJoCo CPU for num_envs={num_envs}."
        )
        return MujocoCpuBackend(mjcf_path, num_envs=num_envs, add_ground=add_ground)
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


def write_metrics(metrics: dict[str, Any], metrics_out: Path | None) -> None:
    """Print metrics, then write JSON, creating the parent directory."""
    import json

    print(json.dumps(metrics, indent=2))
    if metrics_out is None:
        return
    path = Path(metrics_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


@dataclass
class DemoPaths:
    """Canonical model paths for the ported labs."""

    ur5e: Path = field(default_factory=lambda: MODELS_DIR / "ur5e.xml")
    ur5e_probe: Path = field(default_factory=lambda: MODELS_DIR / "ur5e_probe.xml")
    scene_table: Path = field(default_factory=lambda: MODELS_DIR / "scene_table.xml")
    scene_obstacles: Path = field(default_factory=lambda: MODELS_DIR / "scene_obstacles.xml")
