"""Phase 2 trajectory, Lab 1/2 gates, WGL safety, and benchmark parsers."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from labs.lab_01_2link.run import run_lab1  # noqa: E402
from labs.lab_02_ur5e_cube.benchmark import parse_nvidia_smi_compute_apps  # noqa: E402
from labs.lab_02_ur5e_cube.run import (  # noqa: E402
    CUBE_SIDE,
    cube_edges,
    cube_path,
    cube_vertices,
    run_lab2,
)
from shared.runtime import NewtonSim, require_cuda  # noqa: E402
from shared.scenes import build_two_link_scene, build_ur5e_scene, menagerie_available  # noqa: E402
from shared.trajectory import (  # noqa: E402
    cubic_profile,
    min_jerk_profile,
    quintic_profile,
    smooth_time_scale,
)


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


def _host_int_max(attr: object) -> int:
    """Copy a Warp or NumPy contact-count field to host and return the max."""
    if hasattr(attr, "numpy"):
        arr = np.asarray(attr.numpy()).reshape(-1)
    else:
        arr = np.asarray(attr).reshape(-1)
    return int(np.max(arr)) if arr.size else 0


def synced_gpu_ncon(sim: NewtonSim) -> int:
    """Read GPU contact count after an explicit GPU-to-host sync.

    Uses ``mjw_data.ncon`` / ``nacon`` and ``mujoco_warp.get_data_into``.
    ``solver.mj_data.ncon`` is trusted only after that host copy, and only
    when host ``qpos`` matches ``joint_q``.
    """
    if sim.solver_mode != "mujoco_warp":
        raise RuntimeError(f"synced_gpu_ncon requires mujoco_warp, got {sim.solver_mode}")
    mjw_data = getattr(sim.solver, "mjw_data", None)
    mj_model = getattr(sim.solver, "mj_model", None)
    mj_data = getattr(sim.solver, "mj_data", None)
    if mjw_data is None or mj_model is None or mj_data is None:
        raise RuntimeError("GPU solver is missing mjw_data/mj_model/mj_data")
    attr = getattr(mjw_data, "ncon", None)
    source = "mjw_data.ncon"
    if attr is None:
        attr = getattr(mjw_data, "nacon", None)
        source = "mjw_data.nacon"
    if attr is None:
        raise RuntimeError("mjw_data exposes neither ncon nor nacon")
    ncon_gpu = _host_int_max(attr)
    import mujoco_warp

    mujoco_warp.get_data_into(mj_data, mj_model, mjw_data, world_id=0)
    q_host = np.asarray(mj_data.qpos, dtype=np.float64).reshape(-1)
    q_ref = np.asarray(sim.get_qpos(), dtype=np.float64).reshape(-1)
    if q_host.size < q_ref.size or float(np.max(np.abs(q_host[: q_ref.size] - q_ref))) > 2e-3:
        raise RuntimeError("GPU contact host copy is stale: mj_data.qpos does not match joint_q")
    ncon_host = int(mj_data.ncon)
    sim._gpu_ncon_source = source  # type: ignore[attr-defined]
    sim._gpu_ncon_host_after_sync = ncon_host  # type: ignore[attr-defined]
    return ncon_gpu


def empirical_ctrl_response(sim: object, ctrl: np.ndarray, n_steps: int = 1) -> dict[str, object]:
    """Measure whether nonzero ctrl actually moves ``qpos``."""
    q0 = np.asarray(sim.get_qpos(), dtype=np.float64).copy()
    for _ in range(int(n_steps)):
        sim.step(ctrl)
    q1 = np.asarray(sim.get_qpos(), dtype=np.float64).copy()
    n = min(int(ctrl.size), int(q0.size), int(q1.size))
    delta = float(np.max(np.abs(q1[:n] - q0[:n])))
    ctrl_source = None
    newton_model = getattr(sim, "newton_model", None)
    mujoco_ns = getattr(newton_model, "mujoco", None) if newton_model is not None else None
    if mujoco_ns is not None and hasattr(mujoco_ns, "ctrl_source"):
        ctrl_source = np.asarray(mujoco_ns.ctrl_source.numpy()).reshape(-1).tolist()
    return {
        "qpos_delta": delta,
        "moved": bool(delta > 1.0e-8),
        "ctrl_source": ctrl_source,
        "solver_mode": getattr(sim, "solver_mode", None),
        "n_steps": int(n_steps),
    }


def diagnose_ur5e_gap_ncon(sim: object, home: np.ndarray) -> dict[str, int]:
    """Record raw free-space ``ncon`` at ``geom_gap`` 0 and 0.1 on one live sim."""
    mj_model = getattr(sim, "model", None)
    if mj_model is None:
        mj_model = getattr(getattr(sim, "solver", None), "mj_model", None)
    if mj_model is None or not hasattr(mj_model, "geom_gap"):
        raise RuntimeError("diagnose_ur5e_gap_ncon requires a MuJoCo mj_model.geom_gap")
    original = np.asarray(mj_model.geom_gap, dtype=np.float64).copy()
    mjw_model = getattr(getattr(sim, "solver", None), "mjw_model", None)

    def _write_gap(value: float) -> None:
        mj_model.geom_gap[:] = float(value)
        if mjw_model is not None and hasattr(mjw_model, "geom_gap"):
            gap_field = mjw_model.geom_gap
            if hasattr(gap_field, "fill_"):
                gap_field.fill_(float(value))

    def _ncon() -> int:
        if getattr(sim, "solver_mode", None) == "mujoco_warp":
            return int(synced_gpu_ncon(sim))  # type: ignore[arg-type]
        data = getattr(sim, "data", None)
        if data is None:
            data = getattr(getattr(sim, "solver", None), "mj_data", None)
        if data is None:
            raise RuntimeError("No contact data available for gap diagnostic")
        return int(data.ncon)

    _write_gap(0.0)
    sim.reset(home)
    ncon_gap0 = _ncon()
    _write_gap(0.1)
    sim.reset(home)
    ncon_gap01 = _ncon()
    mj_model.geom_gap[:] = original
    if mjw_model is not None and hasattr(mjw_model, "geom_gap") and hasattr(mjw_model.geom_gap, "assign"):
        mjw_model.geom_gap.assign(original.astype(np.float32))
    sim.reset(home)
    return {"ncon_gap0": int(ncon_gap0), "ncon_gap01": int(ncon_gap01)}


def test_cubic_endpoint_velocity_is_zero() -> None:
    """Cubic rest-to-rest profiles hit position endpoints with zero velocity."""
    q0, qf, duration = 0.2, -0.4, 1.5
    p0, v0, _a0 = cubic_profile(q0, qf, duration, 0.0)
    p1, v1, _a1 = cubic_profile(q0, qf, duration, duration)
    assert abs(float(p0) - q0) < 1e-12
    assert abs(float(p1) - qf) < 1e-12
    assert abs(float(v0)) < 1e-12
    assert abs(float(v1)) < 1e-12


def test_quintic_and_min_jerk_endpoint_acc_are_zero() -> None:
    """Quintic and min-jerk profiles zero endpoint velocity and acceleration."""
    q0 = np.array([0.1, -0.2, 0.3])
    qf = np.array([0.4, 0.0, -0.1])
    duration = 2.0
    for fn in (quintic_profile, min_jerk_profile):
        p0, v0, a0 = fn(q0, qf, duration, 0.0)
        p1, v1, a1 = fn(q0, qf, duration, duration)
        assert np.allclose(p0, q0)
        assert np.allclose(p1, qf)
        assert np.allclose(v0, 0.0)
        assert np.allclose(v1, 0.0)
        assert np.allclose(a0, 0.0)
        assert np.allclose(a1, 0.0)


def test_scipy_time_scale_starts_and_stops_at_rest() -> None:
    """The SciPy smoother keeps endpoints and zeros endpoint speed."""
    times = np.linspace(0.0, 1.0, 11)
    values = np.stack([times, times**2], axis=1)
    t, pos, vel, _acc = smooth_time_scale(times, values, duration=2.0, n_samples=21)
    assert t[0] == 0.0
    assert abs(t[-1] - 2.0) < 1e-12
    assert np.allclose(pos[0], values[0], atol=1e-6)
    assert np.allclose(pos[-1], values[-1], atol=1e-6)
    assert np.allclose(vel[0], 0.0, atol=1e-5)
    assert np.allclose(vel[-1], 0.0, atol=1e-5)


def test_lab2_cube_path_covers_every_edge() -> None:
    """Lab 2 walks only cube edges, covers all 12, and returns to the start."""
    path = cube_path()
    verts = cube_vertices()
    edges = {frozenset(edge) for edge in cube_edges()}
    covered = set()
    assert path[0] == path[-1]
    for a, b in zip(path[:-1], path[1:]):
        length = float(np.linalg.norm(verts[a] - verts[b]))
        assert abs(length - CUBE_SIDE) < 1e-12
        covered.add(frozenset((a, b)))
    assert covered == edges


def test_lab1_cpu_square_rms_below_tenth_mm() -> None:
    """Lab 1 CPU gate: 10 cm square RMS < 0.1 mm and zero overflow."""
    payload = run_lab1(device="cpu")
    assert payload["solver_mode"] == "mujoco_cpu"
    assert payload["overflow_count"] == 0
    assert payload["rms_mm"] < 0.1
    assert payload["passed"] is True


@pytest.mark.skipif(not _cuda_available(), reason="CUDA Warp is unavailable; Lab 1 CUDA gate stays unrun")
def test_lab1_cuda_square_rms_below_tenth_mm() -> None:
    """Lab 1 CUDA gate, skipped only when Warp CUDA is missing."""
    payload = run_lab1(device="cuda")
    assert payload["solver_mode"] == "mujoco_warp"
    assert payload["overflow_count"] == 0
    assert payload["rms_mm"] < 0.1


@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
def test_lab2_cpu_n1_cube_gate() -> None:
    """Lab 2 CPU N=1 gate: RMS < 0.5 mm, peak torque < 25 Nm, free-space ncon == 0."""
    payload = run_lab2(device="cpu", num_envs=1)
    assert payload["solver_mode"] == "mujoco_cpu"
    assert payload["overflow_count"] == 0
    assert payload["ncon"] == 0
    assert payload["rms_mm"] < 0.5
    assert payload["peak_torque_nm"] < 25.0
    assert "visual" in payload["visual_classes"]
    assert "eef_collision" in payload["collider_classes"]


@pytest.mark.skipif(not _cuda_available(), reason="CUDA Warp is unavailable; Lab 2 N=1 CUDA gate stays unrun")
@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
def test_lab2_cuda_n1_cube_gate() -> None:
    """Lab 2 CUDA N=1 tracking gate."""
    payload = run_lab2(device="cuda", num_envs=1)
    assert payload["solver_mode"] == "mujoco_warp"
    assert payload["overflow_count"] == 0
    assert payload["ncon"] == 0
    assert payload["rms_mm"] < 0.5
    assert payload["peak_torque_nm"] < 25.0


@pytest.mark.skipif(not _cuda_available(), reason="CUDA Warp is unavailable; Lab 2 N=16 CUDA gate stays unrun")
@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
def test_lab2_cuda_n16_cube_gate() -> None:
    """Lab 2 CUDA N=16 tracking gate."""
    payload = run_lab2(device="cuda", num_envs=16)
    assert payload["solver_mode"] == "mujoco_warp"
    assert payload["overflow_count"] == 0
    assert payload["rms_mm"] < 2.0
    assert payload["peak_torque_nm"] < 25.0


def test_cuda_request_fails_loudly() -> None:
    """``--device cuda`` must raise when Warp CUDA is unavailable."""
    if _cuda_available():
        pytest.skip("CUDA is present; fail-loud path is covered on CPU CI")
    with pytest.raises(RuntimeError, match="CUDA"):
        run_lab1(device="cuda")


@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
@pytest.mark.skipif(not _cuda_available(), reason="CUDA Warp is unavailable; GPU ncon sync stays unrun")
def test_cuda_ur5e_free_space_ncon_zero_from_mjw_data() -> None:
    """CUDA UR5e free-space contacts are read from synced ``mjw_data``, not stale host ncon."""
    bundle = build_ur5e_scene()
    home = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    sim = NewtonSim(bundle, device="cuda")
    sim.reset(home)
    assert sim.solver_mode == "mujoco_warp"
    ncon = synced_gpu_ncon(sim)
    assert ncon == 0
    assert sim.overflow_count == 0
    assert int(getattr(sim, "_gpu_ncon_host_after_sync", -1)) == 0
    mj_model = getattr(sim.solver, "mj_model", None)
    if mj_model is not None:
        # Runtime writes geom_gap to 0; this assertion records the live host value.
        assert float(np.max(np.abs(np.asarray(mj_model.geom_gap)))) == 0.0


@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_ctrl_direct_moves_qpos_on_newton() -> None:
    """CTRL_DIRECT is accepted only if nonzero ctrl changes qpos."""
    bundle = build_two_link_scene(torque_mode=True)
    device = "cuda" if _cuda_available() else "newton-cpu"
    sim = NewtonSim(bundle, device=device)
    report = empirical_ctrl_response(sim, np.array([0.4, -0.3], dtype=np.float64))
    assert report["moved"] is True
    assert report["qpos_delta"] > 1.0e-8
    if report["ctrl_source"] is not None:
        assert all(int(v) == 1 for v in report["ctrl_source"])


@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
def test_ur5e_cpu_nonzero_ctrl_moves_qpos() -> None:
    """Menagerie UR5e position servos move qpos when ctrl differs from home."""
    from labs.lab_02_ur5e_cube.run import Q_HOME
    from shared.runtime import CpuMuJoCoSim

    bundle = build_ur5e_scene(torque_mode=False)
    sim = CpuMuJoCoSim(bundle)
    sim.reset(Q_HOME)
    ctrl = Q_HOME.copy()
    ctrl[0] += 0.25
    report = empirical_ctrl_response(sim, ctrl, n_steps=20)
    assert report["moved"] is True, report
    gap = diagnose_ur5e_gap_ncon(sim, Q_HOME)
    assert gap["ncon_gap0"] == 0, gap
    # Raw comparison only; CUDA gap=0.1 stays unrun on this VM.
    assert "ncon_gap01" in gap


@pytest.mark.skipif(not menagerie_available(), reason="Menagerie UR5e is not installed")
@pytest.mark.skipif(not _newton_available(), reason="Newton is not installed")
def test_ur5e_newton_ctrl_direct_moves_qpos() -> None:
    """UR5e CTRL_DIRECT is accepted only if nonzero position ctrl changes qpos."""
    from labs.lab_02_ur5e_cube.run import Q_HOME

    bundle = build_ur5e_scene(torque_mode=False)
    device = "cuda" if _cuda_available() else "newton-cpu"
    sim = NewtonSim(bundle, device=device)
    sim.reset(Q_HOME)
    ctrl = Q_HOME.copy()
    ctrl[0] += 0.25
    report = empirical_ctrl_response(sim, ctrl, n_steps=20)
    assert report["moved"] is True, report
    if report["ctrl_source"] is not None:
        assert all(int(v) == 1 for v in report["ctrl_source"]), report
    if sim.solver_mode == "mujoco_warp":
        assert synced_gpu_ncon(sim) == 0
    gap = diagnose_ur5e_gap_ncon(sim, Q_HOME)
    assert gap["ncon_gap0"] == 0, gap


def test_render_modules_never_import_mujoco_renderer() -> None:
    """ViewerGL playback modules must not import ``mujoco.Renderer``."""
    files = [
        LAB_DIR / "labs" / "lab_01_2link" / "render_mp4.py",
        LAB_DIR / "labs" / "lab_02_ur5e_cube" / "render_mp4.py",
        LAB_DIR / "labs" / "lab_01_2link" / "run.py",
        LAB_DIR / "labs" / "lab_02_ur5e_cube" / "run.py",
    ]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "mujoco.renderer"
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = {alias.name for alias in node.names}
                assert module != "mujoco.renderer"
                assert not (module == "mujoco" and "Renderer" in names)
                if path.name == "run.py":
                    assert "ViewerGL" not in names
                    assert module != "newton.viewer"


def test_benchmark_pid_vram_parser_and_schema() -> None:
    """nvidia-smi compute-apps CSV parsing and required benchmark keys."""
    parsed = parse_nvidia_smi_compute_apps("1234, 256\n5678, 1024\n")
    assert parsed[1234] == 256.0
    assert parsed[5678] == 1024.0
    from labs.lab_02_ur5e_cube.benchmark import TIMER_COVERS

    assert "write_ctrl" in TIMER_COVERS
    assert "solver_step_or_capture_launch" in TIMER_COVERS
    assert "state_swap" in TIMER_COVERS
