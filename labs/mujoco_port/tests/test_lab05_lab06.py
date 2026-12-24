"""Phase 4 Lab 5 pick-and-place and Lab 6 dual-arm gates."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from labs.lab_05_pick_place.run import run_lab5  # noqa: E402
from labs.lab_06_dual_arm.run import run_lab6, run_m0, run_m2  # noqa: E402
from shared.analytical import AnalyticalModel  # noqa: E402
from shared.dual_arm import BOX_QPOS_ADR as LAB6_BOX_QPOS_ADR  # noqa: E402
from shared.dual_arm import DualArmModel, lab6_home_qpos  # noqa: E402
from shared.floating_base import articulation_slices, mujoco_to_newton_qpos  # noqa: E402
from shared.grasp import (  # noqa: E402
    BOX_QPOS_ADR as LAB5_BOX_QPOS_ADR,
    GraspCollisionChecker,
    compute_grasp_configs,
    gripper_box_contact,
    lab5_home_qpos,
)
from shared.lab34_runtime import (  # noqa: E402
    NewtonFileSim,
    contact_pairs_with_distance,
    live_ncon,
    make_lab34_sim,
    sim_solver_mj_model,
)
from shared.robotiq import site_pose  # noqa: E402
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import (  # noqa: E402
    LAB5_BOX_A_POS,
    LAB5_BOX_HALF,
    LAB5_BOX_MASS,
    LAB5_TABLE_TOP_Z,
    LAB6_BOX_INIT_POS,
    LAB6_LEFT_BASE,
    LAB6_RIGHT_BASE,
    build_lab5_grasp_scene,
    build_lab6_dual_scene,
    menagerie_available,
    robotiq_available,
)
from shared.viewer_replay import is_static_scene_shape  # noqa: E402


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


pytestmark = pytest.mark.skipif(
    not (robotiq_available() and menagerie_available()),
    reason="Menagerie UR5e/Robotiq is missing",
)


@pytest.fixture(scope="module")
def lab5_bundle():
    return build_lab5_grasp_scene()


@pytest.fixture(scope="module")
def lab6_bundle():
    return build_lab6_dual_scene()


class TestLab5Scene:
    """Lab 5 scene geometry, contact options, and grasp IK."""

    def test_scene_matches_source_geometry(self, lab5_bundle) -> None:
        model = lab5_bundle.mj_model
        data = mujoco.MjData(model)
        data.qpos[:] = lab5_home_qpos(lab5_bundle)
        mujoco.mj_forward(model, data)
        assert int(model.nq) == 21
        assert int(model.nu) == 7
        assert float(model.opt.timestep) == pytest.approx(0.001)
        assert float(model.opt.impratio) == pytest.approx(10.0)
        assert int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
        box_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_box"))
        assert float(model.body_mass[box_id]) == pytest.approx(LAB5_BOX_MASS)
        np.testing.assert_allclose(data.xpos[box_id], LAB5_BOX_A_POS, atol=1e-9)
        geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_geom"))
        np.testing.assert_allclose(model.geom_size[geom_id], [LAB5_BOX_HALF] * 3)
        assert float(LAB5_TABLE_TOP_Z) == pytest.approx(0.315)
        pad_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "2f85_left_pad1"))
        assert float(model.geom_friction[pad_id, 0]) == pytest.approx(1.5)
        assert int(model.geom_condim[pad_id]) == 4

    def test_grasp_configs_are_collision_free(self, lab5_bundle) -> None:
        analytical = AnalyticalModel(lab5_bundle.mj_model, lab5_bundle.robot_root_body_id)
        checker = GraspCollisionChecker(lab5_bundle)
        configs = compute_grasp_configs(analytical, checker)
        for q in (configs.q_pregrasp, configs.q_grasp, configs.q_preplace, configs.q_place):
            assert checker.is_collision_free(q)
        pinch, _rot = site_pose(analytical, configs.q_grasp)
        np.testing.assert_allclose(pinch, LAB5_BOX_A_POS, atol=5e-3)

    def test_home_reset_keeps_box_on_table(self, lab5_bundle) -> None:
        sim = make_lab34_sim(lab5_bundle, "cpu")
        sim.reset(lab5_home_qpos(lab5_bundle))
        box = sim.get_qpos()[14:17]
        np.testing.assert_allclose(box, LAB5_BOX_A_POS, atol=1e-9)

    def test_freejoint_quat_conversion_is_identity_without_motion(self, lab5_bundle) -> None:
        qpos = lab5_home_qpos(lab5_bundle)
        converted = mujoco_to_newton_qpos(qpos, articulation_slices(lab5_bundle.mj_model))
        np.testing.assert_allclose(converted[14:17], qpos[14:17])
        np.testing.assert_allclose(converted[17:21], [0.0, 0.0, 0.0, 1.0])

    def test_home_contact_names_use_box_and_table(self, lab5_bundle) -> None:
        sim = make_lab34_sim(lab5_bundle, "cpu")
        sim.reset(lab5_home_qpos(lab5_bundle))
        for _ in range(50):
            sim.step(np.zeros(lab5_bundle.mj_model.nu))
        assert live_ncon(sim) > 0
        names = " ".join(f"{n1} {n2}" for n1, n2, _dist in contact_pairs_with_distance(sim))
        assert "box_geom" in names
        assert "table" in names
        assert gripper_box_contact(sim) is False

    def test_parked_box_has_zero_contacts(self, lab5_bundle) -> None:
        sim = make_lab34_sim(lab5_bundle, "cpu")
        qpos = lab5_home_qpos(lab5_bundle)
        qpos[LAB5_BOX_QPOS_ADR : LAB5_BOX_QPOS_ADR + 3] = (2.0, 2.0, 0.5)
        sim.reset(qpos)
        for _ in range(20):
            sim.step(np.zeros(lab5_bundle.mj_model.nu))
        assert live_ncon(sim) == 0
        assert contact_pairs_with_distance(sim) == []
        assert int(getattr(sim, "get_data_into_calls", 0)) == 0


class TestLab6Scene:
    """Lab 6 dual-arm scene, prefixes, and M0/M2 gates."""

    def test_scene_bases_welds_and_home(self, lab6_bundle) -> None:
        model = lab6_bundle.mj_model
        assert int(model.nq) == 19
        assert int(model.nu) == 12
        left = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_base"))
        right = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_base"))
        np.testing.assert_allclose(model.body_pos[left], LAB6_LEFT_BASE)
        np.testing.assert_allclose(model.body_pos[right], LAB6_RIGHT_BASE)
        assert int(model.neq) == 2
        assert not bool(model.eq_active0[0])
        assert not bool(model.eq_active0[1])
        payload = run_m0(lab6_bundle)
        assert payload["passed"] is True

    def test_fk_ik_gates(self, lab6_bundle) -> None:
        dual = DualArmModel(AnalyticalModel(lab6_bundle.mj_model, lab6_bundle.robot_root_body_id))
        payload = run_m2(lab6_bundle, dual)
        assert payload["passed"] is True
        assert payload["max_fk_error_mm"] < 1.0
        assert payload["max_ik_roundtrip_mm"] < 0.5

    def test_left_right_prefixes_are_distinct(self, lab6_bundle) -> None:
        names = [
            mujoco.mj_id2name(lab6_bundle.mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            for i in range(lab6_bundle.mj_model.nbody)
        ]
        assert any(name.startswith("left_") for name in names)
        assert any(name.startswith("right_") for name in names)
        assert "wrist_3_link" not in names

    def test_home_box_table_contact_names(self, lab6_bundle) -> None:
        sim = make_lab34_sim(lab6_bundle, "cpu")
        sim.reset(lab6_home_qpos(lab6_bundle))
        assert live_ncon(sim) > 0
        names = " ".join(f"{n1} {n2}" for n1, n2, _dist in contact_pairs_with_distance(sim))
        assert "box_geom" in names
        assert "table" in names

    def test_parked_box_can_clear_table_contact(self, lab6_bundle) -> None:
        sim = make_lab34_sim(lab6_bundle, "cpu")
        qpos = lab6_home_qpos(lab6_bundle)
        qpos[LAB6_BOX_QPOS_ADR : LAB6_BOX_QPOS_ADR + 3] = (2.0, 2.0, 0.5)
        sim.reset(qpos)
        for _ in range(20):
            sim.step(np.zeros(lab6_bundle.mj_model.nu))
        assert live_ncon(sim) == 0
        assert contact_pairs_with_distance(sim) == []
        assert int(getattr(sim, "get_data_into_calls", 0)) == 0


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
class TestNewtonCpuCoordMap:
    """Newton CPU reset must keep bundle qpos order and named welds."""

    def test_lab5_reset_roundtrip(self, lab5_bundle) -> None:
        sim = NewtonFileSim(lab5_bundle, device="newton-cpu")
        qpos = lab5_home_qpos(lab5_bundle)
        sim.reset(qpos)
        np.testing.assert_allclose(sim.get_qpos(), qpos, atol=1e-6)
        assert float(sim.dt) == pytest.approx(float(lab5_bundle.mj_model.opt.timestep))
        solver = sim_solver_mj_model(sim)
        assert int(solver.ngeom) < int(lab5_bundle.mj_model.ngeom)

    def test_lab6_reset_roundtrip_and_weld_lookup(self, lab6_bundle) -> None:
        from shared.dual_arm import _resolve_eq_id, set_weld_active, set_weld_relpose

        sim = NewtonFileSim(lab6_bundle, device="newton-cpu")
        qpos = lab6_home_qpos(lab6_bundle)
        sim.reset(qpos)
        np.testing.assert_allclose(sim.get_qpos(), qpos, atol=1e-6)
        np.testing.assert_allclose(sim.get_qpos()[LAB6_BOX_QPOS_ADR : LAB6_BOX_QPOS_ADR + 3], LAB6_BOX_INIT_POS, atol=1e-6)
        solver = sim_solver_mj_model(sim)
        assert int(solver.ngeom) < int(lab6_bundle.mj_model.ngeom)
        assert _resolve_eq_id(solver, "left_grasp") >= 0
        assert _resolve_eq_id(solver, "right_grasp") >= 0
        set_weld_relpose(sim, "left_grasp", "left_wrist_3_link", "box")
        set_weld_active(sim, "left_grasp", True)
        weld_id = _resolve_eq_id(solver, "left_grasp")
        warp_active = np.asarray(sim.solver.mjw_data.eq_active.numpy())
        warp_data = np.asarray(sim.solver.mjw_model.eq_data.numpy())
        assert bool(warp_active[0, weld_id]) is True
        np.testing.assert_allclose(
            np.asarray(warp_data[0, weld_id], dtype=np.float64).reshape(-1)[:11],
            np.asarray(solver.eq_data[weld_id], dtype=np.float64).reshape(-1)[:11],
            atol=1e-5,
        )
        set_weld_active(sim, "left_grasp", False)
        warp_active = np.asarray(sim.solver.mjw_data.eq_active.numpy())
        assert bool(warp_active[0, weld_id]) is False


class TestSharedVisibilityAndWindows:
    """Replay visibility and Windows-safe helpers."""

    def test_new_object_geoms_are_visible_scene_shapes(self) -> None:
        assert is_static_scene_shape("grasp_box/box_geom")
        assert is_static_scene_shape("box_geom")
        assert is_static_scene_shape("target_geom")
        assert is_static_scene_shape("box/box_geom")
        assert is_static_scene_shape("table/table_top")
        assert is_static_scene_shape("ur5e/worldbody/grasp_box/box_geom_64")
        assert is_static_scene_shape("MuJoCo Model/worldbody/box/box_geom_36")
        assert not is_static_scene_shape("2f85_left_pad1")

    def test_solver_geom_names_accept_newton_index_suffix(self) -> None:
        assert solver_geom_name_matches("box_geom", "box_geom")
        assert solver_geom_name_matches("ur5e/worldbody/grasp_box/box_geom_64", "box_geom")
        assert solver_geom_name_matches("MuJoCo Model/worldbody/box/box_geom_36", "box_geom")
        assert solver_geom_name_matches("MuJoCo Model/worldbody/table/table_top_35", "table_top")
        assert not solver_geom_name_matches("ur5e/worldbody/grasp_box/box_geom_extra", "box_geom")
        assert not solver_geom_name_matches("ur5e/worldbody/grasp_box/other_box_geom_64", "box_geom")
        assert not solver_geom_name_matches("prefix_box_geom", "box_geom")
        from shared.dual_arm import solver_label_matches

        assert solver_label_matches(
            "MuJoCo Model_worldbody_left_base_left_shoulder_link_left_upper_arm_link_left_forearm_link_left_wrist_1_link_left_wrist_2_link_left_wrist_3_link",
            "left_wrist_3_link",
        )
        assert solver_label_matches("MuJoCo Model_worldbody_box", "box")
        assert not solver_label_matches("MuJoCo Model_worldbody_sandbox", "box")

    def test_lab_sources_avoid_posix_only_and_pinocchio(self) -> None:
        files = [
            LAB_DIR / "shared" / "grasp.py",
            LAB_DIR / "shared" / "dual_arm.py",
            LAB_DIR / "labs" / "lab_05_pick_place" / "run.py",
            LAB_DIR / "labs" / "lab_06_dual_arm" / "run.py",
            LAB_DIR / "labs" / "lab_05_pick_place" / "render_mp4.py",
            LAB_DIR / "labs" / "lab_06_dual_arm" / "render_mp4.py",
        ]
        for path in files:
            source = path.read_text(encoding="utf-8")
            assert "pinocchio" not in source
            assert "import pin" not in source
            assert "toppra" not in source
            assert 'os.name == "posix"' not in source
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert "/tmp/" not in node.value
                    assert "C:\\\\" not in node.value


class TestCpuGates:
    """CPU execution gates for Lab 5 grasp-lift and Lab 6 M1/M3/M4."""

    def test_lab5_grasp_lift_cpu_gate(self) -> None:
        payload = run_lab5(device="cpu", mode="grasp")
        assert payload["passed"] is True
        assert payload["contact_during_close"] is True
        assert float(payload["lift_box_z"]) > float(LAB5_BOX_A_POS[2] + 0.08)
        assert int(payload["get_data_into_calls"]) == 0

    def test_lab5_cycle_cpu_gate(self) -> None:
        payload = run_lab5(device="cpu", mode="cycle")
        assert payload["passed"] is True
        assert float(payload["box_lateral_error_mm"]) < 30.0

    def test_lab6_m1_m3_m4_cpu_gates(self) -> None:
        m1 = run_lab6(device="cpu", stage="m1")
        assert m1["passed"] is True
        assert float(m1["stages"]["m1"]["max_err_rad"]) < 0.001
        m3 = run_lab6(device="cpu", stage="m3")
        assert m3["passed"] is True
        m4 = run_lab6(device="cpu", stage="m4")
        assert m4["passed"] is True
        assert float(m4["stages"]["m4"]["lift_dz_m"]) >= 0.13
        assert float(m4["stages"]["m4"]["carry_dy_m"]) >= 0.18


def solver_geom_name_matches(name: str, token: str) -> bool:
    """Return True if a solver geom leaf is ``token`` or Newton ``token_<index>``."""
    if not name or not token:
        return False
    return re.search(rf"(^|/){re.escape(token)}(_\d+)?$", str(name)) is not None


def _solver_geom_id(solver, token: str) -> int:
    """Return the compact solver geom id whose leaf name matches ``token``."""
    matches = []
    for geom_id in range(int(solver.ngeom)):
        name = mujoco.mj_id2name(solver, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if solver_geom_name_matches(name, token):
            matches.append(geom_id)
    if len(matches) == 1:
        return matches[0]
    raise AssertionError(f"solver geom {token!r} matched {matches}")


def _assert_sync_budget(sim, n_steps: int) -> None:
    """Contact steps may sync once; free-space steps must skip ``get_data_into``."""
    calls = int(getattr(sim, "get_data_into_calls", 0))
    assert calls <= int(n_steps)
    if live_ncon(sim) == 0:
        before = calls
        assert contact_pairs_with_distance(sim) == []
        assert int(sim.get_data_into_calls) == before


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_available(), reason="Warp CUDA is not available")
class TestCudaGates:
    """CUDA smoke gates. These skip cleanly when Warp CUDA is absent."""

    def test_lab5_compact_ids_and_contact_sync(self, lab5_bundle) -> None:
        sim = make_lab34_sim(lab5_bundle, "cuda")
        solver = sim_solver_mj_model(sim)
        assert int(solver.ngeom) < int(lab5_bundle.mj_model.ngeom)
        box_gid = _solver_geom_id(solver, "box_geom")
        assert 0 <= box_gid < int(solver.ngeom)
        parked = lab5_home_qpos(lab5_bundle)
        parked[LAB5_BOX_QPOS_ADR : LAB5_BOX_QPOS_ADR + 3] = (2.0, 2.0, 0.5)
        sim.reset(parked)
        for _ in range(20):
            sim.step(np.zeros(solver.nu))
        assert live_ncon(sim) == 0
        before = int(sim.get_data_into_calls)
        assert contact_pairs_with_distance(sim) == []
        sim.get_qpos()
        sim.get_qvel()
        assert int(sim.get_data_into_calls) == before
        sim.reset(lab5_home_qpos(lab5_bundle))
        for _ in range(50):
            sim.step(np.zeros(solver.nu))
        assert live_ncon(sim) > 0
        before = int(sim.get_data_into_calls)
        pairs = contact_pairs_with_distance(sim)
        names = " ".join(f"{n1} {n2}" for n1, n2, _dist in pairs)
        assert "box_geom" in names
        assert int(sim.get_data_into_calls) - before <= 1
        payload = run_lab5(device="cuda", mode="grasp")
        assert payload["passed"] is True
        assert payload["contact_during_close"] is True
        assert float(payload["lift_box_z"]) > float(LAB5_BOX_A_POS[2] + 0.08)
        n_steps = int(payload["n_steps"])
        assert int(payload["get_data_into_calls"]) <= n_steps
        assert float(payload["ms_per_step"]) > 0.0
        assert int(payload["ncon_max"]) > 0
        graphed = run_lab5(device="cuda", mode="grasp", graphed=1)
        assert bool(graphed["passed"]) == bool(payload["passed"])
        assert bool(graphed["contact_during_close"]) == bool(payload["contact_during_close"])
        assert float(graphed["lift_box_z"]) == pytest.approx(float(payload["lift_box_z"]), abs=5e-3)
        assert int(graphed["get_data_into_calls"]) <= int(graphed["n_steps"])

    def test_lab6_compact_ids_prefixes_and_fk(self, lab6_bundle) -> None:
        sim = make_lab34_sim(lab6_bundle, "cuda")
        solver = sim_solver_mj_model(sim)
        assert int(solver.ngeom) < int(lab6_bundle.mj_model.ngeom)
        labels = [
            mujoco.mj_id2name(solver, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            for i in range(int(solver.nbody))
        ]
        assert any("left_" in label and "wrist_3_link" in label for label in labels)
        assert any("right_" in label and "wrist_3_link" in label for label in labels)
        parked = lab6_home_qpos(lab6_bundle)
        parked[LAB6_BOX_QPOS_ADR : LAB6_BOX_QPOS_ADR + 3] = (2.0, 2.0, 0.5)
        sim.reset(parked)
        assert live_ncon(sim) == 0
        before = int(sim.get_data_into_calls)
        assert contact_pairs_with_distance(sim) == []
        assert int(sim.get_data_into_calls) == before
        sim.reset(lab6_home_qpos(lab6_bundle))
        assert live_ncon(sim) > 0
        before = int(sim.get_data_into_calls)
        pairs = contact_pairs_with_distance(sim)
        names = " ".join(f"{n1} {n2}" for n1, n2, _dist in pairs)
        assert "box_geom" in names
        assert int(sim.get_data_into_calls) - before <= 1
        t0 = __import__("time").perf_counter()
        n_probe = 20
        for _ in range(n_probe):
            ncon = live_ncon(sim)
            if ncon == 0:
                assert contact_pairs_with_distance(sim) == []
            sim.get_qpos()
            sim.get_qvel()
            sim.step(np.zeros(solver.nu))
        wall_s = __import__("time").perf_counter() - t0
        assert (1000.0 * wall_s / n_probe) < 120.0
        _assert_sync_budget(sim, n_probe + 4)
        payload = run_lab6(device="cuda", stage="m2")
        assert payload["passed"] is True
        assert float(payload["stages"]["m2"]["max_fk_error_mm"]) < 1.0
        assert float(payload["stages"]["m2"]["max_ik_roundtrip_mm"]) < 0.5
        m3 = run_lab6(device="cuda", stage="m3")
        assert m3["passed"] is True
        assert "ncon_max" in m3
        assert int(m3["get_data_into_calls"]) <= int(m3["n_steps"])
        assert float(m3["ms_per_step"]) > 0.0
        graphed = run_lab6(device="cuda", stage="m3", graphed=1)
        assert bool(graphed["passed"]) == bool(m3["passed"])
        assert int(graphed["get_data_into_calls"]) <= int(graphed["n_steps"])

    def test_lab6_weld_sync_and_m4_carry_cuda(self, lab6_bundle) -> None:
        from labs.lab_02_ur5e_cube.run import _capture_step_graph, _launch_graphed_step
        from shared.dual_arm import _resolve_eq_id, set_weld_active, set_weld_relpose

        sim = make_lab34_sim(lab6_bundle, "cuda")
        solver = sim_solver_mj_model(sim)
        sim.reset(lab6_home_qpos(lab6_bundle))
        eq_data = sim.solver.mjw_model.eq_data
        eq_active = sim.solver.mjw_data.eq_active
        assert tuple(eq_data.shape)[1] == int(solver.neq)
        assert tuple(eq_active.shape) == (1, int(solver.neq)) or int(eq_active.shape[1]) == int(solver.neq)
        graph = _capture_step_graph(sim)
        before = int(sim.get_data_into_calls)
        set_weld_relpose(sim, "left_grasp", "left_wrist_3_link", "box")
        set_weld_relpose(sim, "right_grasp", "right_wrist_3_link", "box")
        set_weld_active(sim, "left_grasp", True)
        set_weld_active(sim, "right_grasp", True)
        assert int(sim.get_data_into_calls) - before <= 2
        weld_id = _resolve_eq_id(solver, "left_grasp")
        host_model, host_data, _geoms = sim.sync_host(0)
        warp_active = np.asarray(sim.solver.mjw_data.eq_active.numpy())
        warp_data = np.asarray(sim.solver.mjw_model.eq_data.numpy())
        assert bool(warp_active[0, weld_id]) is True
        np.testing.assert_allclose(
            np.asarray(warp_data[0, weld_id], dtype=np.float64).reshape(-1)[:11],
            np.asarray(host_model.eq_data[weld_id], dtype=np.float64).reshape(-1)[:11],
            atol=1e-5,
        )
        _launch_graphed_step(sim, np.zeros(solver.nu), graph)
        sim.note_solver_step()
        warp_active = np.asarray(sim.solver.mjw_data.eq_active.numpy())
        assert bool(warp_active[0, weld_id]) is True
        set_weld_active(sim, "left_grasp", False)
        set_weld_active(sim, "right_grasp", False)
        warp_active = np.asarray(sim.solver.mjw_data.eq_active.numpy())
        assert bool(warp_active[0, weld_id]) is False
        right_id = _resolve_eq_id(solver, "right_grasp")
        assert bool(warp_active[0, right_id]) is False
        _launch_graphed_step(sim, np.zeros(solver.nu), graph)
        sim.note_solver_step()
        warp_active = np.asarray(sim.solver.mjw_data.eq_active.numpy())
        assert bool(warp_active[0, weld_id]) is False
        assert bool(warp_active[0, right_id]) is False
        del host_data

        ung = run_lab6(device="cuda", stage="m4", graphed=0)
        assert ung["passed"] is True
        assert float(ung["stages"]["m4"]["carry_dy_m"]) >= 0.18
        assert float(ung["stages"]["m4"]["rot_err_deg"]) < 10.0
        graphed_m4 = run_lab6(device="cuda", stage="m4", graphed=1)
        assert graphed_m4["passed"] is True
        assert float(graphed_m4["stages"]["m4"]["carry_dy_m"]) >= 0.18
        assert float(graphed_m4["stages"]["m4"]["rot_err_deg"]) < 10.0
