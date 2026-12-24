"""Phase 3 Lab 3 force control and Lab 4 RRT* slalom gates."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from labs.lab_03_ur5e_force.run import (  # noqa: E402
    CONTACT_DETECT_N,
    DEFAULT_APPROACH_HEIGHT,
    DT,
    F_DESIRED,
    HybridGains,
    TABLE_SURFACE_Z,
    TRACE_KD,
    TRACE_KP,
    XY_HOLD,
    _read_force,
    _solver_contact_ids,
    generate_line_trajectory,
    run_hybrid_force_sim,
    run_lab3,
    run_line_trace,
    _hybrid_metrics,
    _trace_metrics,
)
from labs.lab_04_rrt_slalom.run import run_lab4  # noqa: E402
from shared.analytical import AnalyticalModel  # noqa: E402
from shared.lab34_runtime import (  # noqa: E402
    NewtonFileSim,
    live_ncon,
    make_lab34_sim,
    obstacle_contacts,
    sim_arm_torques_to_ctrl,
    sim_mj_model_data,
    sim_solver_mj_model,
)
from shared.runtime import CpuMuJoCoSim, sync_sim_world  # noqa: E402
from shared.planning import (  # noqa: E402
    MIN_CLEARANCE_M,
    SLALOM_WAYPOINTS,
    CollisionChecker,
    densify_path,
    parameterize_topp_ra,
    scaled_limits,
    shortcut_path,
)
from shared.robotiq import (  # noqa: E402
    arm_qpos,
    arm_qvel,
    clip_torques,
    compute_above_table_config,
    ee_body_ids,
    gravity_torque,
    newton_collider_classes,
    pad_arm_qpos,
    read_contact_force_z,
    site_jacobian_arm,
    site_pose,
    table_geom_id,
)
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import build_ur5e_robotiq_scene, robotiq_available  # noqa: E402


def _cuda_available() -> bool:
    try:
        require_cuda()
        return True
    except RuntimeError:
        return False


def _newton_available() -> bool:
    try:
        import newton  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not robotiq_available(), reason="Menagerie UR5e/Robotiq is missing")


@pytest.fixture(scope="module")
def table_bundle():
    return build_ur5e_robotiq_scene(with_table=True)


@pytest.fixture(scope="module")
def slalom_bundle():
    return build_ur5e_robotiq_scene(with_obstacles=True)


class TestLab34Scenes:
    """Scene compile, class filters, and file-path Newton loading."""

    def test_table_scene_dims_and_classes(self, table_bundle) -> None:
        model = table_bundle.mj_model
        assert int(model.nq) == 14
        assert int(model.nv) == 14
        assert int(model.nu) == 7
        assert float(model.opt.timestep) == pytest.approx(0.001)
        assert "2f85_collision" in table_bundle.collider_classes
        assert "2f85_pad_box1" in table_bundle.collider_classes
        assert "collision" in table_bundle.collider_classes
        assert newton_collider_classes(table_bundle.collider_classes) == table_bundle.collider_classes
        source = (LAB_DIR / "shared" / "robotiq.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        regex_hits = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == ".*collision.*"
        ]
        assert regex_hits == []

    def test_newton_loads_mjcf_from_file_path(self) -> None:
        source = (LAB_DIR / "shared" / "robotiq.py").read_text(encoding="utf-8")
        assert "builder.add_mjcf(" in source
        assert "str(bundle.xml_path)" in source
        runtime = (LAB_DIR / "shared" / "lab34_runtime.py").read_text(encoding="utf-8")
        assert "add_bundle_mjcf(builder, bundle)" in runtime
        assert "xml_text" not in runtime

    def test_no_contact_force_above_table(self, table_bundle) -> None:
        analytical = AnalyticalModel(table_bundle.mj_model, table_bundle.robot_root_body_id)
        q_above = compute_above_table_config(analytical, np.array([0.4, 0.0]))
        data = mujoco.MjData(table_bundle.mj_model)
        data.qpos[:] = pad_arm_qpos(table_bundle.mj_model, q_above)
        mujoco.mj_forward(table_bundle.mj_model, data)
        fz = read_contact_force_z(
            table_bundle.mj_model,
            data,
            ee_body_ids(table_bundle.mj_model),
            table_geom_id(table_bundle.mj_model),
        )
        assert fz == 0.0

    def test_cuda_request_fails_without_fallback(self, table_bundle) -> None:
        if _cuda_available():
            pytest.skip("CUDA is available")
        with pytest.raises(RuntimeError, match="CUDA"):
            make_lab34_sim(table_bundle, "cuda")


class TestLineTrajectory:
    """Lab 3 quintic XY line."""

    def test_start_end_and_zero_endpoint_velocity(self) -> None:
        pos, vel = generate_line_trajectory(np.array([0.40, 0.0]), np.array([0.45, 0.0]), 6.0)
        assert np.allclose(pos[0], [0.40, 0.0])
        assert np.allclose(pos[-1], [0.45, 0.0])
        assert np.allclose(vel[0], 0.0, atol=1e-10)
        assert np.allclose(vel[-1], 0.0, atol=1e-10)
        assert np.all(np.diff(pos[:, 0]) >= -1e-15)


class TestLab3ForceControl:
    """Hybrid 5 N hold and constant-force line trace."""

    def test_hold_force_and_xy_gates(self) -> None:
        gains = HybridGains(F_desired=F_DESIRED)
        results = run_hybrid_force_sim(gains=gains, duration=8.0)
        metrics = _hybrid_metrics(results, XY_HOLD, gains)
        assert metrics["contact_established"]
        assert abs(metrics["mean_force_n"] - 5.0) < 1.0
        assert metrics["in_band_pct"] > 90.0
        assert metrics["max_xy_error_mm"] < 5.0
        assert metrics["passed"]

    def test_line_trace_force_and_xy_gates(self) -> None:
        gains = HybridGains(K_p=TRACE_KP, K_d=TRACE_KD, F_desired=F_DESIRED)
        results = run_line_trace(gains=gains, settle_time=1.5, trace_duration=6.0, post_time=0.5)
        metrics = _trace_metrics(results, gains)
        assert metrics["trace_reached"]
        assert metrics["in_band_pct"] > 90.0
        assert metrics["max_xy_error_mm"] < 5.0
        assert metrics["passed"]

    def test_run_lab3_line_payload(self) -> None:
        payload = run_lab3(device="cpu", mode="line")
        assert payload["passed"] is True
        assert payload["solver_mode"] == "mujoco_cpu"
        assert payload["f_desired_n"] == 5.0
        assert payload["overflow_count"] == 0
        assert payload["get_data_into_calls"] == 0
        assert payload["wall_s"] > 0.0
        assert payload["ms_per_step"] > 0.0
        assert "ncon_max" in payload


class TestLab4Planning:
    """Collision checker, shortcutting, and slalom gate."""

    def test_home_is_obstacle_clear(self, slalom_bundle) -> None:
        checker = CollisionChecker(slalom_bundle)
        q_home = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
        assert checker.compute_min_obstacle_distance(q_home) > MIN_CLEARANCE_M

    def test_shortcut_preserves_endpoints(self, slalom_bundle) -> None:
        checker = CollisionChecker(slalom_bundle)
        q0 = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
        q1 = q0.copy()
        q1[0] += 0.2
        path = [q0, 0.5 * (q0 + q1), q1]
        short = shortcut_path(path, checker, max_iter=20, seed=42)
        assert np.allclose(short[0], q0)
        assert np.allclose(short[-1], q1)

    def test_quintic_fallback_respects_limits(self) -> None:
        path = [np.zeros(6), np.array([0.2, -0.1, 0.1, 0.0, 0.0, 0.0])]
        dense = densify_path(path, max_step=0.02)
        vel_lim, acc_lim = scaled_limits()
        times, q_traj, qd_traj, qdd = parameterize_topp_ra(dense, vel_lim, acc_lim, dt=0.001)
        assert times[0] == 0.0
        assert np.allclose(q_traj[0], dense[0])
        assert np.allclose(q_traj[-1], dense[-1])
        assert np.all(np.abs(qd_traj) <= vel_lim + 1e-6)
        assert qdd.shape == q_traj.shape

    def test_slalom_waypoints_are_nine(self) -> None:
        assert len(SLALOM_WAYPOINTS) == 9
        assert all(abs(float(wp[2]) - 0.56) < 1e-12 for wp in SLALOM_WAYPOINTS)

    def test_run_lab4_cpu_gate(self) -> None:
        payload = run_lab4(device="cpu")
        assert payload["passed"] is True
        assert payload["rms_rad"] < 0.05
        assert payload["final_err_rad"] < 0.10
        assert payload["min_clearance_m"] >= 0.03
        assert payload["obstacle_contact_count"] == 0
        assert payload["overflow_count"] == 0
        assert payload["n_waypoints"] == 9
        assert payload["get_data_into_calls"] == 0
        assert payload["wall_s"] > 0.0
        assert payload["ms_per_step"] > 0.0
        assert payload["ncon_max"] >= 0


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_newton_cpu_file_sim_resets(table_bundle) -> None:
    sim = NewtonFileSim(table_bundle, device="newton-cpu")
    analytical = AnalyticalModel(table_bundle.mj_model, table_bundle.robot_root_body_id)
    q_above = compute_above_table_config(analytical, np.array([0.4, 0.0]))
    q_full = pad_arm_qpos(table_bundle.mj_model, q_above)
    sim.reset(q_full)
    assert sim.solver_mode == "newton_cpu"
    mapped = sim.get_qpos()
    assert mapped.shape[0] == 14
    assert np.allclose(mapped[:6], q_full[:6], atol=2e-3)
    mj_model, mj_data, _geoms = sim_mj_model_data(sim)
    assert mj_model.nq == 14
    assert mj_data.qpos.shape[0] == 14


class _WarpArray:
    """Minimal Warp-like array used to mock ``mjw_data`` fields."""

    def __init__(self, value: np.ndarray) -> None:
        self._value = np.asarray(value)

    def numpy(self) -> np.ndarray:
        return self._value


class _MockMjwData:
    """Host-backed stand-in for CUDA ``mjw_data`` on this CPU-only VM."""

    def __init__(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData, ncon: int) -> None:
        self.qpos = _WarpArray(np.asarray(mj_data.qpos, dtype=np.float64).reshape(1, int(mj_model.nq)))
        self.qvel = _WarpArray(np.asarray(mj_data.qvel, dtype=np.float64).reshape(1, int(mj_model.nv)))
        self.actuator_length = _WarpArray(
            np.asarray(mj_data.actuator_length, dtype=np.float64).reshape(1, int(mj_model.nu))
        )
        self.actuator_velocity = _WarpArray(
            np.asarray(mj_data.actuator_velocity, dtype=np.float64).reshape(1, int(mj_model.nu))
        )
        self.nacon = _WarpArray(np.array([int(ncon)], dtype=np.int32))
        self.ncon = self.nacon
        self.naconmax = max(int(ncon), 1)


def _cpu_table_contact_state(table_bundle) -> tuple[np.ndarray, np.ndarray]:
    """Descend the CPU Lab 3 approach until the first table contact."""
    analytical = AnalyticalModel(table_bundle.mj_model, table_bundle.robot_root_body_id)
    q_start = compute_above_table_config(analytical, np.array([0.4, 0.0]))
    cpu = CpuMuJoCoSim(table_bundle)
    cpu.reset(pad_arm_qpos(table_bundle.mj_model, q_start))
    for i in range(6000):
        t = i * DT
        q = arm_qpos(cpu.get_qpos())
        qd = arm_qvel(cpu.get_qvel())
        z_target = max(DEFAULT_APPROACH_HEIGHT - 0.05 * t, TABLE_SURFACE_Z - 0.002)
        x_target = np.array([0.4, 0.0, z_target], dtype=np.float64)
        pos, _rot = site_pose(analytical, q)
        jac = site_jacobian_arm(analytical, q)[:3, :]
        force = 800.0 * (x_target - pos) + 80.0 * (-(jac @ qd))
        tau = clip_torques(jac.T @ force + gravity_torque(analytical, q))
        cpu.step(sim_arm_torques_to_ctrl(cpu, tau))
        if int(cpu.data.ncon) > 0:
            return cpu.get_qpos().copy(), cpu.get_qvel().copy()
    raise RuntimeError("CPU Lab 3 approach never reached table contact")


def _install_mock_warp(sim: NewtonFileSim, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Pretend a newton-cpu solver is CUDA and count ``get_data_into`` calls."""
    mj_model, mj_data = sim._solver_model_data()
    mock = _MockMjwData(mj_model, mj_data, int(mj_data.ncon))
    if not hasattr(sim, "_original_mjw_data"):
        sim._original_mjw_data = sim.solver.mjw_data
    sim.solver_mode = "mujoco_warp"
    sim.solver.mjw_data = mock
    calls = {"n": 0}

    def _fake_get_data_into(*_args, **_kwargs) -> None:
        calls["n"] += 1

    def _fake_warp_geoms(_mjw_data, _world_id, ncon: int) -> list[tuple[int, int]]:
        pairs = []
        for i in range(int(ncon)):
            contact = mj_data.contact[i]
            pairs.append((int(contact.geom1), int(contact.geom2)))
        return pairs

    import mujoco_warp
    import shared.contacts as contacts

    monkeypatch.setattr(mujoco_warp, "get_data_into", _fake_get_data_into)
    monkeypatch.setattr(contacts, "warp_contact_geoms", _fake_warp_geoms)
    sim.get_data_into_calls = 0
    sim.note_solver_step()
    return calls


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_compact_solver_geom_ids_read_table_force(table_bundle) -> None:
    """Compact solver ids, not bundle ids, must drive the Lab 3 force reader."""
    assert int(table_bundle.mj_model.ngeom) == 63
    assert table_geom_id(table_bundle.mj_model) == 58
    assert int(mujoco.mj_name2id(table_bundle.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "2f85_right_pad1")) == 42
    qpos, qvel = _cpu_table_contact_state(table_bundle)
    sim = NewtonFileSim(table_bundle, device="newton-cpu")
    sim.reset(qpos, qvel)
    solver_model = sim_solver_mj_model(sim)
    ee_ids, table_gid = _solver_contact_ids(sim)
    fz = 0.0
    mj_model = solver_model
    mj_data = sim.solver.mj_data
    for _ in range(8):
        sim.step(np.zeros(solver_model.nu))
        mj_model, mj_data, _geoms = sim_mj_model_data(sim)
        if int(mj_data.ncon) > 0:
            fz = read_contact_force_z(mj_model, mj_data, ee_ids, table_gid, None)
            if fz > 0.0:
                break
    assert int(solver_model.ngeom) == 29
    assert table_geom_id(solver_model) == 24
    pad_gid = None
    for geom_id in range(int(solver_model.ngeom)):
        name = mujoco.mj_id2name(solver_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.endswith("2f85_right_pad1_44") or name.endswith("/2f85_right_pad1_44"):
            pad_gid = geom_id
            break
    assert pad_gid == 16
    assert table_gid == 24
    assert ee_ids
    assert int(mj_data.ncon) >= 1
    contact_geoms = [
        (int(mj_data.contact[i].geom1), int(mj_data.contact[i].geom2)) for i in range(int(mj_data.ncon))
    ]
    assert (16, 24) in contact_geoms or (24, 16) in contact_geoms
    host_pairs = list(contact_geoms)
    mj_data.contact[0].geom1 = 20
    mj_data.contact[0].geom2 = -1
    fz = read_contact_force_z(mj_model, mj_data, ee_ids, table_gid, contact_geoms)
    assert fz > 0.0
    with pytest.raises(RuntimeError, match="table_gid"):
        read_contact_force_z(mj_model, mj_data, ee_ids, 58, contact_geoms)
    for i, (g1, g2) in enumerate(host_pairs):
        mj_data.contact[i].geom1 = g1
        mj_data.contact[i].geom2 = g2


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_get_data_into_call_counts(table_bundle, monkeypatch: pytest.MonkeyPatch) -> None:
    """Free-space steps must not sync; contact steps sync at most once."""
    analytical = AnalyticalModel(table_bundle.mj_model, table_bundle.robot_root_body_id)
    q_above = compute_above_table_config(analytical, np.array([0.4, 0.0]))
    sim = NewtonFileSim(table_bundle, device="newton-cpu")
    sim.reset(pad_arm_qpos(table_bundle.mj_model, q_above))
    assert live_ncon(sim) == 0
    calls = _install_mock_warp(sim, monkeypatch)
    ee_ids, table_gid = _solver_contact_ids(sim)
    sim.get_qpos()
    sim.get_qvel()
    assert live_ncon(sim) == 0
    assert _read_force(sim, ee_ids, table_gid) == 0.0
    assert obstacle_contacts(sim) == []
    sim_arm_torques_to_ctrl(sim, np.zeros(6))
    assert calls["n"] == 0
    assert sim.get_data_into_calls == 0

    qpos, qvel = _cpu_table_contact_state(table_bundle)
    sim.solver_mode = "newton_cpu"
    sim.solver.mjw_data = sim._original_mjw_data
    sim.reset(qpos, qvel)
    for _ in range(8):
        sim.step(np.zeros(sim.solver.mj_model.nu))
        if int(sim.solver.mj_data.ncon) > 0:
            break
    assert int(sim.solver.mj_data.ncon) > 0
    calls = _install_mock_warp(sim, monkeypatch)
    assert live_ncon(sim) > 0
    ee_ids, table_gid = _solver_contact_ids(sim)
    fz = _read_force(sim, ee_ids, table_gid)
    assert fz > 0.0
    sync_sim_world(sim, 0)
    sim_mj_model_data(sim)
    sim_arm_torques_to_ctrl(sim, np.zeros(6))
    assert calls["n"] <= 1
    assert sim.get_data_into_calls <= 1


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_device_state_matches_host_mj_data(table_bundle) -> None:
    """Device-read qpos/qvel/actuator fields must match host mj_data."""
    analytical = AnalyticalModel(table_bundle.mj_model, table_bundle.robot_root_body_id)
    q_above = compute_above_table_config(analytical, np.array([0.4, 0.0]))
    sim = NewtonFileSim(table_bundle, device="newton-cpu")
    sim.reset(pad_arm_qpos(table_bundle.mj_model, q_above))
    sim.step(np.zeros(sim.solver.mj_model.nu))
    mj_model, mj_data = sim._solver_model_data()
    host_qpos = np.asarray(mj_data.qpos, dtype=np.float64).copy()
    host_qvel = np.asarray(mj_data.qvel, dtype=np.float64).copy()
    host_length = np.asarray(mj_data.actuator_length, dtype=np.float64).copy()
    host_velocity = np.asarray(mj_data.actuator_velocity, dtype=np.float64).copy()
    mock = _MockMjwData(mj_model, mj_data, int(mj_data.ncon))
    sim.solver.mjw_data = mock
    sim.solver_mode = "mujoco_warp"
    assert np.allclose(sim.get_qpos(), host_qpos)
    assert np.allclose(sim.get_qvel(), host_qvel)
    assert np.allclose(sim.device_actuator_length(), host_length)
    assert np.allclose(sim.device_actuator_velocity(), host_velocity)
    ctrl_host = sim_arm_torques_to_ctrl(sim, np.array([1.0, -0.5, 0.25, 0.1, -0.1, 0.05]))
    assert ctrl_host.shape[0] == int(mj_model.nu)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_available(), reason="CUDA is not available")
def test_cuda_lab3_contact_and_lab4_step_cost(table_bundle, slalom_bundle) -> None:
    """CUDA Lab 3 must see table force; Lab 4 must keep step cost bounded."""
    analytical = AnalyticalModel(table_bundle.mj_model, table_bundle.robot_root_body_id)
    q_above = compute_above_table_config(analytical, np.array([0.4, 0.0]))
    lab3 = make_lab34_sim(table_bundle, "cuda")
    lab3.reset(pad_arm_qpos(table_bundle.mj_model, q_above))
    ee_ids, table_gid = _solver_contact_ids(lab3)
    assert live_ncon(lab3) == 0
    assert _read_force(lab3, ee_ids, table_gid) == 0.0
    qpos, qvel = _cpu_table_contact_state(table_bundle)
    lab3.reset(qpos, qvel)
    lab3.step(np.zeros(lab3.solver.mj_model.nu))
    fz = _read_force(lab3, ee_ids, table_gid)
    contact_established = bool(fz > CONTACT_DETECT_N)
    assert fz > 0.0
    assert contact_established
    assert lab3.get_data_into_calls <= 2

    lab4 = make_lab34_sim(slalom_bundle, "cuda")
    t0 = __import__("time").perf_counter()
    n_steps = 20
    for _ in range(n_steps):
        ncon = live_ncon(lab4)
        if ncon == 0:
            assert obstacle_contacts(lab4, obstacle_tokens=("box_",)) == []
        lab4.get_qpos()
        lab4.get_qvel()
        sim_arm_torques_to_ctrl(lab4, np.zeros(6))
        lab4.step(np.zeros(lab4.solver.mj_model.nu))
    wall_s = __import__("time").perf_counter() - t0
    ms_per_step = 1000.0 * wall_s / n_steps
    if int(np.max([live_ncon(lab4)])) == 0:
        assert lab4.get_data_into_calls == 0
    else:
        assert lab4.get_data_into_calls <= n_steps + 2
    assert ms_per_step < 120.0


class _ArrayView:
    """Tiny Warp-like array for ViewerGL origin tests."""

    def __init__(self, value: np.ndarray) -> None:
        self._value = np.asarray(value)

    def numpy(self) -> np.ndarray:
        return self._value


class _OriginModel:
    """Stand-in Newton model with a chosen ``body_world_start``."""

    def __init__(self, starts: np.ndarray) -> None:
        self.body_world_start = _ArrayView(starts)


class _OriginState:
    """Stand-in Newton state with ``body_q``."""

    def __init__(self, body_q: np.ndarray) -> None:
        self.body_q = _ArrayView(body_q)


class _OriginViewer:
    """Stand-in ViewerGL with ``world_offsets``."""

    def __init__(self, offsets: np.ndarray) -> None:
        self.world_offsets = _ArrayView(offsets)


def _assert_rendered_origin_cases(render_origin, body_count: int) -> None:
    """Check exclusive-end and in-range ``body_world_start`` layouts."""
    body_q = np.zeros((body_count, 7), dtype=np.float64)
    body_q[0, :3] = np.array([0.10, -0.20, 0.30])
    body_q[1, :3] = np.array([0.40, 0.50, 0.60])
    offsets = np.array([[1.0, 2.0, 3.0], [9.0, 9.0, 9.0]], dtype=np.float64)
    viewer = _OriginViewer(offsets)
    state = _OriginState(body_q)
    exclusive = render_origin(
        _OriginModel(np.array([body_count, body_count, body_count], dtype=np.int32)),
        state,
        viewer,
    )
    assert np.allclose(exclusive, body_q[0, :3] + offsets[0, :3])
    in_range = render_origin(_OriginModel(np.array([1, body_count], dtype=np.int32)), state, viewer)
    assert np.allclose(in_range, body_q[1, :3] + offsets[0, :3])


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_lab3_rendered_origin_handles_exclusive_body_world_start(table_bundle) -> None:
    """Lab 3 ViewerGL origin must survive Newton 1.9 exclusive ``body_world_start``."""
    from labs.lab_03_ur5e_force.render_mp4 import rendered_origin

    sim = NewtonFileSim(table_bundle, device="newton-cpu")
    body_q = np.asarray(sim.state_0.body_q.numpy(), dtype=np.float64)
    starts = np.asarray(sim.newton_model.body_world_start.numpy(), dtype=np.int32)
    assert body_q.shape[0] == 22
    assert int(starts[0]) == 22
    offsets = np.array([[0.25, -0.50, 0.75]], dtype=np.float64)
    origin = rendered_origin(sim.newton_model, sim.state_0, _OriginViewer(offsets))
    assert np.allclose(origin, body_q[0, :3] + offsets[0, :3])
    _assert_rendered_origin_cases(rendered_origin, body_count=22)


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_lab4_rendered_origin_handles_exclusive_body_world_start(slalom_bundle) -> None:
    """Lab 4 ViewerGL origin must survive Newton 1.9 exclusive ``body_world_start``."""
    from labs.lab_04_rrt_slalom.render_mp4 import rendered_origin

    sim = NewtonFileSim(slalom_bundle, device="newton-cpu")
    body_q = np.asarray(sim.state_0.body_q.numpy(), dtype=np.float64)
    starts = np.asarray(sim.newton_model.body_world_start.numpy(), dtype=np.int32)
    assert body_q.shape[0] == 26
    assert int(starts[0]) == 26
    offsets = np.array([[0.25, -0.50, 0.75]], dtype=np.float64)
    origin = rendered_origin(sim.newton_model, sim.state_0, _OriginViewer(offsets))
    assert np.allclose(origin, body_q[0, :3] + offsets[0, :3])
    _assert_rendered_origin_cases(rendered_origin, body_count=26)


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_show_scene_shapes_hides_robot_colliders(table_bundle, slalom_bundle) -> None:
    """Replay visibility keeps robot collision meshes hidden and scene geoms shown."""
    import newton
    from labs.lab_03_ur5e_force.render_mp4 import _show_scene_shapes as show_lab3
    from labs.lab_04_rrt_slalom.render_mp4 import _show_scene_shapes as show_lab4

    visible = int(newton.ShapeFlags.VISIBLE)
    lab3 = NewtonFileSim(table_bundle, device="newton-cpu")
    show_lab3(lab3.newton_model)
    flags3 = np.asarray(lab3.newton_model.shape_flags.numpy(), dtype=np.int32)
    labels3 = list(lab3.newton_model.shape_label)
    table_ids = [i for i, name in enumerate(labels3) if "/table/" in str(name)]
    robot_collision = [
        i
        for i, name in enumerate(labels3)
        if str(name).split("/")[-1].endswith("_visual") is False
        and "/table/" not in str(name)
        and "/floor" not in str(name)
        and "attachment_site" not in str(name)
        and "2f85_pinch" not in str(name)
    ]
    assert table_ids
    assert all(int(flags3[i]) & visible for i in table_ids)
    assert robot_collision
    assert all((int(flags3[i]) & visible) == 0 for i in robot_collision)

    lab4 = NewtonFileSim(slalom_bundle, device="newton-cpu")
    show_lab4(lab4.newton_model)
    flags4 = np.asarray(lab4.newton_model.shape_flags.numpy(), dtype=np.int32)
    labels4 = list(lab4.newton_model.shape_label)
    box_ids = [i for i, name in enumerate(labels4) if "/box_" in str(name)]
    assert box_ids
    assert all(int(flags4[i]) & visible for i in box_ids)
