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
    F_DESIRED,
    HybridGains,
    TRACE_KD,
    TRACE_KP,
    XY_HOLD,
    generate_line_trajectory,
    run_hybrid_force_sim,
    run_lab3,
    run_line_trace,
    _hybrid_metrics,
    _trace_metrics,
)
from labs.lab_04_rrt_slalom.run import run_lab4  # noqa: E402
from shared.analytical import AnalyticalModel  # noqa: E402
from shared.lab34_runtime import NewtonFileSim, make_lab34_sim, sim_mj_model_data  # noqa: E402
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
    compute_above_table_config,
    ee_body_ids,
    newton_collider_classes,
    pad_arm_qpos,
    read_contact_force_z,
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
