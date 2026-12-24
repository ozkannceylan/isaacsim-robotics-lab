"""MjSpec scene export with POSIX absolute mesh paths and Phase 1 builders."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent.parent
CACHE_DIR = LAB_DIR / ".cache" / "scenes"

TWO_LINK_XML = """
<mujoco model="two_link_phase1">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="0.1" armature="0.01"/>
    <geom contype="1" conaffinity="1"/>
  </default>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom name="base_plate" type="cylinder" size="0.06 0.015" pos="0 0 -0.015" mass="0"
            contype="0" conaffinity="0"/>
      <body name="link1">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
        <geom name="geom1" type="capsule" fromto="0 0 0  0.3 0 0" size="0.022" mass="1"/>
        <body name="link2" pos="0.3 0 0">
          <joint name="joint2" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
          <geom name="geom2" type="capsule" fromto="0 0 0  0.3 0 0" size="0.018" mass="0.7"/>
          <body name="ee_body" pos="0.3 0 0">
            <geom name="ee_sphere" type="sphere" size="0.022" mass="0.05"/>
            <site name="end_effector" pos="0.015 0 0" size="0.005"/>
          </body>
        </body>
      </body>
    </body>
    <body name="drop_box" pos="0.85 0 0.28">
      <freejoint name="drop_box_free"/>
      <geom name="drop_box_geom" type="box" size="0.04 0.04 0.04" mass="0.25"/>
    </body>
    <geom name="drop_pad" type="box" size="0.14 0.14 0.02" pos="0.85 0 0.02"/>
  </worldbody>
  <actuator>
    {actuators}
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class SceneBundle:
    """Compiled scene plus Newton class filters and solver capacities."""

    xml_path: Path
    mj_model: mujoco.MjModel
    visual_classes: tuple[str, ...]
    collider_classes: tuple[str, ...]
    robot_root_body_id: int
    njmax: int
    nconmax: int


def menagerie_dir(override: Path | None = None) -> Path:
    """Return the Menagerie checkout path."""
    if override is not None:
        return Path(override).resolve()
    env = os.environ.get("MENAGERIE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "third_party" / "mujoco_menagerie").resolve()


def menagerie_available(override: Path | None = None) -> bool:
    """Return True if the UR5e Menagerie XML is present."""
    return (menagerie_dir(override) / "universal_robots_ur5e" / "ur5e.xml").is_file()


def robotiq_available(override: Path | None = None) -> bool:
    """Return True if Menagerie UR5e and Robotiq 2F-85 XML files are present."""
    root = menagerie_dir(override)
    return menagerie_available(override) and (root / "robotiq_2f85" / "2f85.xml").is_file()


def _resolve_asset(path_str: str, asset_roots: Iterable[Path], subdir: str) -> Path:
    """Resolve a mesh or texture file against candidate asset roots."""
    raw = Path(path_str)
    if raw.is_absolute():
        resolved = raw.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Asset file does not exist: {resolved}")
        return resolved
    candidates: list[Path] = []
    for root in asset_roots:
        root = Path(root).resolve()
        candidates.extend([root / path_str, root / subdir / path_str, root / "assets" / path_str])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Could not resolve asset {path_str!r} under {list(asset_roots)}")


def absolutize_spec_assets(spec: mujoco.MjSpec, asset_roots: Iterable[Path]) -> None:
    """Rewrite mesh/texture files to absolute POSIX paths and clear search dirs.

    ``mujoco.MjSpec.to_xml()`` keeps relative ``meshdir``. Absolute POSIX paths
    plus empty ``meshdir`` / ``texturedir`` keep cache exports loadable.
    """
    roots = [Path(root).resolve() for root in asset_roots]
    meshdir = spec.meshdir or ""
    texturedir = spec.texturedir or ""
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = _resolve_asset(mesh.file, roots, meshdir).as_posix()
    for texture in spec.textures:
        if getattr(texture, "file", ""):
            texture.file = _resolve_asset(texture.file, roots, texturedir).as_posix()
    spec.meshdir = ""
    spec.texturedir = ""
    spec.strippath = False


def collect_geom_classes(spec: mujoco.MjSpec) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Collect visual and collider class names, including attach prefixes."""
    visual: set[str] = set()
    collider: set[str] = set()

    def walk(body: mujoco.MjsBody) -> None:
        for geom in body.geoms:
            class_name = getattr(getattr(geom, "classname", None), "name", "") or ""
            if not class_name or class_name == "main":
                continue
            lowered = class_name.lower()
            if "visual" in lowered:
                visual.add(class_name)
            if any(token in lowered for token in ("collision", "collider", "foot", "pad")):
                collider.add(class_name)
        for child in body.bodies:
            walk(child)

    walk(spec.worldbody)
    return tuple(sorted(visual)), tuple(sorted(collider))


def _robot_root_body_id(model: mujoco.MjModel, preferred: tuple[str, ...]) -> int:
    """Return the first matching robot root body id, never the world body."""
    for name in preferred:
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
        if body_id > 0:
            return body_id
    if model.nbody > 1:
        return 1
    raise RuntimeError("Scene has no robot root body")


def _prefer_robotiq_contact(spec: mujoco.MjSpec) -> None:
    """Keep Robotiq elliptic cone / impratio after ``spec.attach``.

    Menagerie UR5e defaults are ``impratio=1`` and a pyramidal cone. The 2F-85
    child asks for ``impratio=10`` and an elliptic cone. ``attach`` keeps the
    parent values, which weakens friction grasping. Lab 5 therefore writes the
    child contact options onto the compiled scene.
    """
    spec.option.impratio = 10.0
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC


def _raise_robotiq_pad_friction(spec: mujoco.MjSpec) -> None:
    """Match Lab 5 pad friction ``1.5`` and ``condim=4`` on the 2F-85 pads."""

    def walk(body: mujoco.MjsBody) -> None:
        for geom in body.geoms:
            name = geom.name or ""
            if "pad" in name:
                geom.friction = [1.5, 0.005, 0.0001]
                geom.condim = 4
        for child in body.bodies:
            walk(child)

    walk(spec.worldbody)


def export_spec_to_xml(
    spec: mujoco.MjSpec,
    cache_key: str,
    asset_roots: Iterable[Path],
) -> SceneBundle:
    """Absolutize assets, write cached XML, compile, and collect class filters."""
    absolutize_spec_assets(spec, asset_roots)
    visual_classes, collider_classes = collect_geom_classes(spec)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    xml_path = CACHE_DIR / f"{cache_key}.xml"
    xml_text = spec.to_xml()
    xml_path.write_text(xml_text, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    nconmax = max(64, int(data.ncon) + 32, int(model.ngeom) * 2)
    njmax = max(128, int(data.nefc) + 64, int(model.nv) * 8)
    return SceneBundle(
        xml_path=xml_path,
        mj_model=model,
        visual_classes=visual_classes,
        collider_classes=collider_classes,
        robot_root_body_id=_robot_root_body_id(model, ("base", "left_base", "pelvis")),
        njmax=njmax,
        nconmax=nconmax,
    )


def build_two_link_scene(torque_mode: bool = True) -> SceneBundle:
    """Build the Lab 1 planar two-link arm plus a contact drop box."""
    if torque_mode:
        actuators = (
            '<motor name="torque1" joint="joint1" ctrlrange="-5 5"/>'
            '<motor name="torque2" joint="joint2" ctrlrange="-5 5"/>'
        )
        key = "two_link_torque"
    else:
        actuators = (
            '<position name="pos1" joint="joint1" ctrlrange="-3.14 3.14" kp="50" kv="5"/>'
            '<position name="pos2" joint="joint2" ctrlrange="-3.14 3.14" kp="50" kv="5"/>'
        )
        key = "two_link_position"
    spec = mujoco.MjSpec.from_string(TWO_LINK_XML.format(actuators=actuators))
    return export_spec_to_xml(spec, key, asset_roots=[CACHE_DIR, LAB_DIR])


def build_ur5e_scene(
    menagerie_dir: Path | None = None,
    torque_mode: bool = False,
) -> SceneBundle:
    """Build the real Menagerie UR5e scene from ``universal_robots_ur5e/ur5e.xml``."""
    root = globals()["menagerie_dir"](menagerie_dir)
    xml_path = root / "universal_robots_ur5e" / "ur5e.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Menagerie UR5e XML not found at {xml_path}. Run tools/setup_menagerie.py first."
        )
    spec = mujoco.MjSpec.from_file(str(xml_path))
    if torque_mode:
        for actuator in list(spec.actuators):
            spec.delete(actuator)
        for joint_name, limit in (
            ("shoulder_pan_joint", 150.0),
            ("shoulder_lift_joint", 150.0),
            ("elbow_joint", 150.0),
            ("wrist_1_joint", 28.0),
            ("wrist_2_joint", 28.0),
            ("wrist_3_joint", 28.0),
        ):
            actuator = spec.add_actuator()
            actuator.name = joint_name.replace("_joint", "_motor")
            actuator.target = joint_name
            actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
            actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
            actuator.gainprm[0] = 1.0
            actuator.ctrlrange = np.array([-limit, limit], dtype=np.float64)
            actuator.forcelimited = True
            actuator.forcerange = np.array([-limit, limit], dtype=np.float64)
    key = "ur5e_torque" if torque_mode else "ur5e_position"
    return export_spec_to_xml(spec, key, asset_roots=[xml_path.parent, xml_path.parent / "assets"])


# Lab 3 / Lab 4 scene constants from mujoco-robotics-lab lab3_common / lab4_common.
LAB34_DT = 0.001
LAB3_TABLE_POS = np.array([0.45, 0.0, 0.30], dtype=np.float64)
LAB3_TABLE_SIZE = np.array([0.30, 0.40, 0.015], dtype=np.float64)
LAB4_OBSTACLE_SPECS = (
    ("box_1", (0.40, -0.15, 0.415), (0.05, 0.05, 0.10), (0.85, 0.22, 0.22, 1.0)),
    ("box_2", (0.50, 0.15, 0.415), (0.05, 0.05, 0.10), (0.85, 0.45, 0.10, 1.0)),
    ("box_3", (0.60, -0.15, 0.415), (0.05, 0.05, 0.10), (0.85, 0.22, 0.22, 1.0)),
    ("box_4", (0.70, 0.15, 0.415), (0.05, 0.05, 0.10), (0.85, 0.45, 0.10, 1.0)),
)


def _add_lab3_floor(spec: mujoco.MjSpec) -> None:
    """Add the Lab 3 checker floor plane."""
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.rgba = [0.78, 0.78, 0.78, 1.0]


def _add_lab3_table(spec: mujoco.MjSpec) -> None:
    """Add the Lab 3 tabletop and four legs."""
    table = spec.worldbody.add_body()
    table.name = "table"
    table.pos = LAB3_TABLE_POS.tolist()
    top = table.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.size = LAB3_TABLE_SIZE.tolist()
    top.rgba = [0.55, 0.38, 0.20, 1.0]
    leg_half = [0.02, 0.02, float(LAB3_TABLE_POS[2]) / 2.0]
    leg_offsets = (
        (0.25, 0.35, -float(LAB3_TABLE_POS[2]) / 2.0 - float(LAB3_TABLE_SIZE[2])),
        (-0.25, 0.35, -float(LAB3_TABLE_POS[2]) / 2.0 - float(LAB3_TABLE_SIZE[2])),
        (0.25, -0.35, -float(LAB3_TABLE_POS[2]) / 2.0 - float(LAB3_TABLE_SIZE[2])),
        (-0.25, -0.35, -float(LAB3_TABLE_POS[2]) / 2.0 - float(LAB3_TABLE_SIZE[2])),
    )
    for i, (lx, ly, lz) in enumerate(leg_offsets):
        leg = table.add_geom()
        leg.name = f"table_leg_{i}"
        leg.type = mujoco.mjtGeom.mjGEOM_BOX
        leg.size = leg_half
        leg.pos = [lx, ly, lz]
        leg.rgba = [0.35, 0.35, 0.35, 1.0]


def _add_lab4_obstacles(spec: mujoco.MjSpec) -> None:
    """Add the four staggered Lab 4 slalom boxes."""
    for name, position, half_extents, rgba in LAB4_OBSTACLE_SPECS:
        body = spec.worldbody.add_body()
        body.name = name
        body.pos = list(position)
        geom = body.add_geom()
        geom.name = f"{name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(half_extents)
        geom.rgba = list(rgba)


def build_ur5e_robotiq_scene(
    menagerie_dir: Path | None = None,
    with_table: bool = False,
    with_obstacles: bool = False,
) -> SceneBundle:
    """Build Menagerie UR5e + Robotiq 2F-85, optionally with the Lab 3/4 table.

    The gripper is attached at ``attachment_site`` with prefix ``2f85_``, matching
    ``mujoco-robotics-lab`` Lab 3. Timestep is ``0.001``. Mesh paths are absolutized
    so Newton ``add_mjcf`` can load the cached XML from a file path.
    """
    root = globals()["menagerie_dir"](menagerie_dir)
    ur5e_xml = root / "universal_robots_ur5e" / "ur5e.xml"
    grip_xml = root / "robotiq_2f85" / "2f85.xml"
    if not ur5e_xml.is_file() or not grip_xml.is_file():
        raise FileNotFoundError(
            "Menagerie UR5e or Robotiq 2F-85 XML is missing. Run tools/setup_menagerie.py first."
        )
    spec = mujoco.MjSpec.from_file(str(ur5e_xml))
    gripper = mujoco.MjSpec.from_file(str(grip_xml))
    attach_site = next(site for site in spec.sites if site.name == "attachment_site")
    spec.attach(gripper, prefix="2f85_", site=attach_site)
    spec.option.timestep = LAB34_DT
    _add_lab3_floor(spec)
    if with_table or with_obstacles:
        _add_lab3_table(spec)
    if with_obstacles:
        _add_lab4_obstacles(spec)
    if with_obstacles:
        key = "ur5e_2f85_slalom"
    elif with_table:
        key = "ur5e_2f85_table"
    else:
        key = "ur5e_2f85"
    return export_spec_to_xml(
        spec,
        key,
        asset_roots=[
            ur5e_xml.parent,
            ur5e_xml.parent / "assets",
            grip_xml.parent,
            grip_xml.parent / "assets",
        ],
    )


# Lab 5 scene constants from mujoco-robotics-lab lab5_common / scene_grasp.xml.
LAB5_TABLE_POS = np.array([0.45, 0.0, 0.300], dtype=np.float64)
LAB5_TABLE_SIZE = np.array([0.35, 0.45, 0.015], dtype=np.float64)
LAB5_TABLE_TOP_Z = float(LAB5_TABLE_POS[2] + LAB5_TABLE_SIZE[2])
LAB5_BOX_HALF = 0.020
LAB5_BOX_MASS = 0.15
LAB5_BOX_A_POS = np.array([0.35, 0.20, LAB5_TABLE_TOP_Z + LAB5_BOX_HALF], dtype=np.float64)
LAB5_BOX_B_POS = np.array([0.35, -0.20, LAB5_TABLE_TOP_Z + LAB5_BOX_HALF], dtype=np.float64)

# Lab 6 scene constants from mujoco-robotics-lab lab6_common / scene_dual.xml.
LAB6_LEFT_BASE = np.array([0.0, 0.0, 0.0], dtype=np.float64)
LAB6_RIGHT_BASE = np.array([1.0, 0.0, 0.0], dtype=np.float64)
LAB6_TABLE_POS = np.array([0.5, 0.0, 0.15], dtype=np.float64)
LAB6_TABLE_SIZE = np.array([0.20, 0.30, 0.02], dtype=np.float64)
LAB6_TABLE_SURFACE_Z = float(LAB6_TABLE_POS[2] + LAB6_TABLE_SIZE[2])
LAB6_BOX_HALF = np.array([0.15, 0.075, 0.075], dtype=np.float64)
LAB6_BOX_INIT_POS = np.array(
    [0.5, 0.0, LAB6_TABLE_SURFACE_Z + float(LAB6_BOX_HALF[2])],
    dtype=np.float64,
)
LAB6_BOX_DENSITY = 296.0


def _add_lab5_table(spec: mujoco.MjSpec) -> None:
    """Add the Lab 5 table: centre ``[0.45, 0, 0.300]``, half-size ``[0.35, 0.45, 0.015]``."""
    table = spec.worldbody.add_body()
    table.name = "table"
    table.pos = LAB5_TABLE_POS.tolist()
    top = table.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.size = LAB5_TABLE_SIZE.tolist()
    top.rgba = [0.75, 0.60, 0.40, 1.0]
    top.friction = [0.8, 0.005, 0.0001]
    leg_half = [0.025, 0.025, 0.300]
    leg_offsets = (
        (-0.30, 0.40, -0.300),
        (-0.30, -0.40, -0.300),
        (0.30, 0.40, -0.300),
        (0.30, -0.40, -0.300),
    )
    for i, (lx, ly, lz) in enumerate(leg_offsets):
        leg = table.add_geom()
        leg.name = f"table_leg_{i}"
        leg.type = mujoco.mjtGeom.mjGEOM_BOX
        leg.size = leg_half
        leg.pos = [lx, ly, lz]
        leg.rgba = [0.60, 0.50, 0.30, 1.0]


def build_lab5_grasp_scene(menagerie_dir: Path | None = None) -> SceneBundle:
    """Build Lab 5 Menagerie UR5e + Robotiq with the source grasp table and cube.

    Scene geometry matches ``scene_grasp.xml``: table surface ``z=0.315``,
    40 mm cube mass ``0.15`` at ``BOX_A``, visual target pad at ``BOX_B``.
    The custom Lab 5 jaw is replaced by Menagerie Robotiq 2F-85. After attach
    the scene keeps the Robotiq elliptic cone and ``impratio=10``.
    """
    root = globals()["menagerie_dir"](menagerie_dir)
    ur5e_xml = root / "universal_robots_ur5e" / "ur5e.xml"
    grip_xml = root / "robotiq_2f85" / "2f85.xml"
    if not ur5e_xml.is_file() or not grip_xml.is_file():
        raise FileNotFoundError(
            "Menagerie UR5e or Robotiq 2F-85 XML is missing. Run tools/setup_menagerie.py first."
        )
    spec = mujoco.MjSpec.from_file(str(ur5e_xml))
    gripper = mujoco.MjSpec.from_file(str(grip_xml))
    attach_site = next(site for site in spec.sites if site.name == "attachment_site")
    spec.option.timestep = LAB34_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    _prefer_robotiq_contact(spec)
    spec.attach(gripper, prefix="2f85_", site=attach_site)
    _raise_robotiq_pad_friction(spec)
    _add_lab3_floor(spec)
    _add_lab5_table(spec)
    box = spec.worldbody.add_body()
    box.name = "grasp_box"
    box.pos = LAB5_BOX_A_POS.tolist()
    free = box.add_freejoint()
    free.name = "box_joint"
    geom = box.add_geom()
    geom.name = "box_geom"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [LAB5_BOX_HALF, LAB5_BOX_HALF, LAB5_BOX_HALF]
    geom.mass = LAB5_BOX_MASS
    geom.friction = [1.5, 0.005, 0.0001]
    geom.solimp = [0.99, 0.99, 0.001, 0.5, 2.0]
    geom.solref = [0.002, 1.0]
    geom.condim = 4
    geom.rgba = [0.85, 0.30, 0.10, 1.0]
    pad = spec.worldbody.add_body()
    pad.name = "target_pad"
    pad.pos = [float(LAB5_BOX_B_POS[0]), float(LAB5_BOX_B_POS[1]), 0.316]
    marker = pad.add_geom()
    marker.name = "target_geom"
    marker.type = mujoco.mjtGeom.mjGEOM_BOX
    marker.size = [0.025, 0.025, 0.001]
    marker.rgba = [0.10, 0.80, 0.20, 0.5]
    marker.contype = 0
    marker.conaffinity = 0
    return export_spec_to_xml(
        spec,
        "lab5_grasp",
        asset_roots=[
            ur5e_xml.parent,
            ur5e_xml.parent / "assets",
            grip_xml.parent,
            grip_xml.parent / "assets",
        ],
    )


def _add_lab6_ee_sites(spec: mujoco.MjSpec) -> None:
    """Add source Lab 6 EE sites: ``pos=0 0.1 0``, ``quat=0.7071 -0.7071 0 0``."""
    wanted = {
        "left_wrist_3_link": "left_ee_site",
        "right_wrist_3_link": "right_ee_site",
    }
    found: set[str] = set()

    def walk(body: mujoco.MjsBody) -> None:
        name = body.name or ""
        if name in wanted:
            site = body.add_site()
            site.name = wanted[name]
            site.pos = [0.0, 0.1, 0.0]
            site.quat = [0.7071, -0.7071, 0.0, 0.0]
            site.size = [0.012, 0.012, 0.012]
            found.add(name)
        for child in body.bodies:
            walk(child)

    walk(spec.worldbody)
    missing = set(wanted) - found
    if missing:
        raise RuntimeError(f"Dual-arm scene is missing wrist bodies: {sorted(missing)}")


def build_lab6_dual_scene(menagerie_dir: Path | None = None) -> SceneBundle:
    """Build the Lab 6 dual Menagerie UR5e scene with the source table and box.

    Both bases keep the Menagerie orientation. Left base is the origin, right
    base is ``[1, 0, 0]``. The source lab has no Robotiq grippers; cooperative
    carry uses weld constraints, matching ``scene_dual.xml``.
    """
    root = globals()["menagerie_dir"](menagerie_dir)
    ur5e_xml = root / "universal_robots_ur5e" / "ur5e.xml"
    if not ur5e_xml.is_file():
        raise FileNotFoundError(
            f"Menagerie UR5e XML not found at {ur5e_xml}. Run tools/setup_menagerie.py first."
        )
    spec = mujoco.MjSpec()
    spec.option.timestep = LAB34_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    left = mujoco.MjSpec.from_file(str(ur5e_xml))
    right = mujoco.MjSpec.from_file(str(ur5e_xml))
    left_frame = spec.worldbody.add_frame()
    left_frame.pos = LAB6_LEFT_BASE.tolist()
    right_frame = spec.worldbody.add_frame()
    right_frame.pos = LAB6_RIGHT_BASE.tolist()
    spec.attach(left, prefix="left_", frame=left_frame)
    spec.attach(right, prefix="right_", frame=right_frame)
    _add_lab6_ee_sites(spec)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.rgba = [0.78, 0.78, 0.78, 1.0]
    table = spec.worldbody.add_body()
    table.name = "table"
    table.pos = LAB6_TABLE_POS.tolist()
    top = table.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.size = LAB6_TABLE_SIZE.tolist()
    top.friction = [0.8, 0.005, 0.0001]
    top.rgba = [0.55, 0.35, 0.20, 1.0]
    for i, (lx, ly) in enumerate(((-0.16, -0.26), (0.16, -0.26), (-0.16, 0.26), (0.16, 0.26))):
        leg = table.add_geom()
        leg.name = f"table_leg_{i}"
        leg.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        leg.size = [0.025, 0.065, 0.0]
        leg.pos = [lx, ly, -0.085]
        leg.rgba = [0.30, 0.30, 0.30, 1.0]
        leg.contype = 0
        leg.conaffinity = 0
    box = spec.worldbody.add_body()
    box.name = "box"
    box.pos = LAB6_BOX_INIT_POS.tolist()
    free = box.add_freejoint()
    free.name = "box_freejoint"
    geom = box.add_geom()
    geom.name = "box_geom"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = LAB6_BOX_HALF.tolist()
    geom.density = LAB6_BOX_DENSITY
    geom.friction = [2.0, 0.01, 0.001]
    geom.solref = [0.01, 1.0]
    geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    geom.condim = 4
    geom.rgba = [0.90, 0.70, 0.20, 1.0]
    for name, body1 in (("left_grasp", "left_wrist_3_link"), ("right_grasp", "right_wrist_3_link")):
        weld = spec.add_equality()
        weld.name = name
        weld.type = mujoco.mjtEq.mjEQ_WELD
        weld.objtype = mujoco.mjtObj.mjOBJ_BODY
        weld.name1 = body1
        weld.name2 = "box"
        weld.active = False
    bundle = export_spec_to_xml(
        spec,
        "lab6_dual",
        asset_roots=[ur5e_xml.parent, ur5e_xml.parent / "assets"],
    )
    return bundle
