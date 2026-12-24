"""MJCF loading, include inlining, and CPU MuJoCo stability checks."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import mujoco
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from runtime import (  # noqa: E402
    MODELS_DIR,
    MujocoCpuBackend,
    _count_pair_contacts,
    _vertical_force_from_contacts,
    label_matches,
    make_backend,
    parse_mjcf_option,
    resolve_backend,
    resolve_device,
    resolve_mjcf_with_includes,
    resolve_named_id,
    robot_body_matches,
    robot_geom_matches,
)


MODEL_FILES = (
    "ur5e.xml",
    "ur5e_probe.xml",
    "scene_table.xml",
    "scene_obstacles.xml",
)


def test_models_are_self_contained_primitives() -> None:
    """Every shipped MJCF loads and uses primitive geoms only."""
    for name in MODEL_FILES:
        xml = resolve_mjcf_with_includes(MODELS_DIR / name)
        assert "<include" not in xml
        assert "mesh" not in xml.lower()
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nq >= 6
        assert model.nu == 6


def test_robot_models_have_no_floor_plane() -> None:
    """Robot MJCFs omit the floor so Newton replication adds one ground."""
    for name in ("ur5e.xml", "ur5e_probe.xml"):
        text = (MODELS_DIR / name).read_text(encoding="utf-8")
        assert 'type="plane"' not in text


def test_scene_include_inlining_keeps_one_table() -> None:
    """Inlining keeps the table, robot defaults, timestep, and contact excludes."""
    xml = resolve_mjcf_with_includes(MODELS_DIR / "scene_table.xml")
    assert "shoulder_pan_joint" in xml
    assert "table_top" in xml
    assert "probe_tip" in xml
    assert xml.count("<include") == 0
    assert "<default>" in xml
    assert xml.count("<exclude") == 28
    timestep, integrator = parse_mjcf_option(xml)
    assert timestep == 0.001
    assert integrator == "RK4"
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.opt.timestep == 0.001
    assert model.nexclude == 28


def test_cpu_backend_steps_without_nan() -> None:
    """A short torque-free rollout stays finite."""
    backend = MujocoCpuBackend(MODELS_DIR / "ur5e.xml", num_envs=1, add_ground=True)
    q = np.array([[-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]])
    backend.reset(q)
    for _ in range(20):
        backend.step(np.zeros((1, 6)))
    assert np.all(np.isfinite(backend.get_q()))
    assert np.all(np.isfinite(backend.get_ee_pos()))


def test_probe_force_is_zero_in_free_space() -> None:
    """Contact force is zero before the probe touches the table."""
    backend = MujocoCpuBackend(MODELS_DIR / "scene_table.xml", num_envs=1, add_ground=True)
    backend.reset(np.array([[-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]]))
    reading = backend.read_force()
    assert reading.ok
    assert reading.source == "mj_contactForce"
    assert float(reading.force_n[0]) == 0.0
    assert backend.datas[0].ncon == 0


def test_probe_force_is_positive_on_table_contact() -> None:
    """A pressed probe reports a positive upward contact force."""
    from kinematics import Q_HOME, home_rotation, solve_ik

    backend = MujocoCpuBackend(MODELS_DIR / "scene_table.xml", num_envs=1, add_ground=True)
    q, ok, _err = solve_ik(
        np.array([0.40, -0.12, 0.175]),
        q_init=Q_HOME,
        rot_des=home_rotation(),
        max_iter=120,
    )
    assert ok
    backend.reset(q)
    assert backend.datas[0].ncon >= 1
    reading = backend.read_force()
    assert reading.ok
    assert float(reading.force_n[0]) > 1.0


def test_free_space_self_contacts_are_excluded() -> None:
    """Arm self-contacts stay at zero at home and along a short cube path."""
    from demo_cube_draw import build_cube_joint_trajectory
    from kinematics import Q_HOME, home_rotation

    backend = MujocoCpuBackend(MODELS_DIR / "ur5e.xml", num_envs=1, add_ground=False)
    backend.reset(Q_HOME)
    assert backend.datas[0].ncon == 0
    _targets, joints = build_cube_joint_trajectory(60, home_rotation())
    for q in joints:
        backend.reset(q)
        assert backend.datas[0].ncon == 0


def test_newton_underscore_body_and_slash_geom_names() -> None:
    """Live Newton 1.9 body names use underscores; geom names use slash paths."""
    body = "ur5e_port_scene_obstacles_worldbody_base_shoulder_upper_arm"
    assert robot_body_matches(body)
    assert robot_body_matches("ur5e_port_scene_table_worldbody_base")
    assert not robot_body_matches("ur5e_port_scene_obstacles_worldbody_table")
    assert not robot_body_matches("ground_plane")
    robot_geom = "ur5e_port_scene_obstacles/worldbody/base/shoulder/shoulder_geom_10"
    assert robot_geom_matches(robot_geom, body)
    assert robot_geom_matches(
        "ur5e_port_scene_table/worldbody/base/shoulder/upper_arm/forearm/wrist_1/wrist_2/wrist_3/tool0/probe_tip_13",
        "ur5e_port_scene_table_worldbody_base_shoulder_upper_arm_forearm_wrist_1_wrist_2_wrist_3_tool0",
    )
    assert not robot_geom_matches(
        "ur5e_port_scene_obstacles/worldbody/obstacle_1/obs1_5",
        "ur5e_port_scene_obstacles_worldbody_obstacle_1",
    )
    assert not robot_geom_matches(
        "ur5e_port_scene_table/worldbody/table/table_top_4",
        "ur5e_port_scene_table_worldbody_table",
    )
    assert not robot_geom_matches("ground_plane_15", "ground_plane")


def test_contact_geoms_override_corrupted_host_ids() -> None:
    """Warp geom pairs win over corrupted host ``contact.geom1/geom2`` values."""
    from kinematics import Q_HOME, home_rotation, solve_ik

    backend = MujocoCpuBackend(MODELS_DIR / "scene_table.xml", num_envs=1, add_ground=True)
    q, ok, _err = solve_ik(
        np.array([0.40, -0.12, 0.175]),
        q_init=Q_HOME,
        rot_des=home_rotation(),
        max_iter=120,
    )
    assert ok
    backend.reset(q)
    data = backend.datas[0]
    assert data.ncon >= 1
    probe_id = resolve_named_id(backend.model, mujoco.mjtObj.mjOBJ_GEOM, "probe_tip")
    table_id = resolve_named_id(backend.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    true_pairs = [(int(data.contact[i].geom1), int(data.contact[i].geom2)) for i in range(data.ncon)]
    expected = _vertical_force_from_contacts(backend.model, data, probe_id, table_id)
    assert expected > 1.0
    pair_count = _count_pair_contacts(data, {probe_id}, {table_id})
    assert pair_count >= 1
    for i in range(data.ncon):
        data.contact[i].geom1 = 0
        data.contact[i].geom2 = 1
    assert _vertical_force_from_contacts(backend.model, data, probe_id, table_id) == 0.0
    assert _count_pair_contacts(data, {probe_id}, {table_id}) == 0
    restored = _vertical_force_from_contacts(
        backend.model, data, probe_id, table_id, contact_geoms=true_pairs
    )
    assert abs(restored - expected) < 1e-9
    assert _count_pair_contacts(data, {probe_id}, {table_id}, contact_geoms=true_pairs) == pair_count


def test_newton_label_suffix_matching() -> None:
    """Newton path labels match the MJCF name or a unique ``name_<index>`` suffix."""
    assert label_matches("probe_tip", "probe_tip")
    assert label_matches("world/robot/probe_tip_13", "probe_tip")
    assert label_matches("table_top_4", "table_top")
    assert label_matches("obs1_4", "obs1")
    assert not label_matches("obs10", "obs1")
    assert not label_matches("probe_tip_extra", "probe_tip")


def test_resolve_device_cpu_and_auto_fallback() -> None:
    """Device probing never raises for auto, and explicit CUDA fails loudly."""
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}
    if resolve_device("auto") == "cpu":
        try:
            resolve_device("cuda")
        except RuntimeError as exc:
            assert "CUDA" in str(exc)
        else:
            raise AssertionError("resolve_device('cuda') must raise when CUDA is unavailable")


def test_explicit_newton_backend_raises_when_missing() -> None:
    """An explicit Newton request raises instead of falling back to CPU."""
    try:
        import newton  # noqa: F401
    except ImportError:
        try:
            resolve_backend("newton")
        except RuntimeError as exc:
            assert "Newton" in str(exc)
        else:
            raise AssertionError("resolve_backend('newton') must raise when Newton is missing")
    else:
        assert resolve_backend("newton") == "newton"


def test_cpu_multi_env_uses_mujoco_backend() -> None:
    """CPU batches with more than one world run on the MuJoCo backend."""
    backend = make_backend(
        MODELS_DIR / "ur5e.xml",
        backend="mujoco",
        device="cpu",
        num_envs=2,
        add_ground=True,
    )
    assert backend.name == "mujoco"
    assert backend.num_envs == 2
    backend.reset(np.repeat(np.array([[-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]]), 2, axis=0))
    backend.step(np.zeros((2, 6)))
    assert backend.get_q().shape == (2, 6)


def test_source_modules_parse() -> None:
    """Every runtime module is valid Python."""
    for path in sorted(SRC_DIR.glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
