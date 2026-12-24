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
        robot_root_body_id=_robot_root_body_id(model, ("base", "pelvis")),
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
