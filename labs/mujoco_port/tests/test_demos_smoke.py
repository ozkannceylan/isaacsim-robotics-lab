"""Smoke tests for the three demos plus capture and benchmark helpers."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark import serialize_results  # noqa: E402
from capture import draw_hud_overlay, grid_camera_pose, warp_frame_to_rgb  # noqa: E402
from runtime import DEFAULT_SPACING  # noqa: E402
from demo_cube_draw import (  # noqa: E402
    CUBE_EDGES,
    CUBE_SIDE,
    cube_draw_path,
    cube_vertices,
    run_cube_draw,
)
from demo_force_table import run_force_table  # noqa: E402
from demo_obstacle_slalom import run_obstacle_slalom  # noqa: E402


def test_cube_path_segments_are_cube_edges() -> None:
    """Every drawn segment is a cube edge, and the walk is closed."""
    path = cube_draw_path()
    assert path[0] == path[-1]
    verts = cube_vertices()
    covered = set()
    for a, b in zip(path[:-1], path[1:]):
        length = float(np.linalg.norm(verts[a] - verts[b]))
        assert abs(length - CUBE_SIDE) < 1e-9
        covered.add(frozenset((a, b)))
    assert covered == CUBE_EDGES


def test_cube_draw_rmse_gate() -> None:
    """Cube drawing tracks within 10 mm RMSE on the MuJoCo CPU backend."""
    metrics = run_cube_draw(
        backend="mujoco",
        device="cpu",
        num_envs=1,
        steps=2200,
        record_dir=None,
    )
    assert metrics["rmse_mm"] < 10.0


def test_cube_draw_multi_env_gates() -> None:
    """Phase-shifted cube draws stay under the RMSE gate for 2 and 16 envs."""
    for num_envs in (2, 16):
        metrics = run_cube_draw(
            backend="mujoco",
            device="cpu",
            num_envs=num_envs,
            steps=2200,
            record_dir=None,
        )
        assert metrics["rmse_mm"] < 10.0
        assert metrics["max_error_mm"] < 40.0


def test_force_table_regulation_gate() -> None:
    """Table trace holds 5 N in band and keeps XY error under 10 mm."""
    metrics = run_force_table(
        backend="mujoco",
        device="cpu",
        num_envs=1,
        steps=26000,
        record_dir=None,
    )
    assert metrics["contact_established"]
    assert metrics["in_band_pct"] >= 85.0
    assert metrics["max_xy_error_mm"] < 10.0
    assert abs(metrics["mean_fz"] - 5.0) < 1.0


def test_obstacle_slalom_clearance_gate() -> None:
    """Slalom execution has zero obstacle contacts and tight joint tracking."""
    metrics = run_obstacle_slalom(
        backend="mujoco",
        device="cpu",
        num_envs=1,
        record_dir=None,
    )
    assert metrics["obstacle_contact_count"] == 0
    assert metrics["min_obstacle_clearance_m"] > 0.0
    assert np.isfinite(metrics["min_obstacle_clearance_m"])
    assert metrics["joint_tracking_rms_rad"] < 0.05
    assert metrics["table_contact_count"] == 0
    assert metrics["floor_contact_count"] == 0


def test_centered_n16_camera_covers_replicate_span() -> None:
    """Fallback framing covers the centered N=16 span from -2.1 m to 2.1 m."""
    cam_pos, _pitch, _yaw = grid_camera_pose(16, DEFAULT_SPACING)
    assert float(np.linalg.norm(cam_pos[:2])) > 2.1


def test_hud_overlay_and_frame_conversion() -> None:
    """HUD drawing and Warp-like frame conversion work without ViewerGL."""
    rgba = np.zeros((32, 48, 4), dtype=np.uint8)
    rgba[..., 0] = 40
    rgba[..., 3] = 255
    rgb = warp_frame_to_rgb(rgba)
    assert rgb.shape == (32, 48, 3)
    overlaid = draw_hud_overlay(
        rgb,
        title="smoke",
        backend="mujoco",
        device="cpu",
        num_envs=1,
        sim_time=0.25,
        metric_label="RMSE_mm",
        metric_value="1.00",
    )
    assert overlaid.shape == rgb.shape
    assert not np.array_equal(overlaid, rgb)


def test_benchmark_serialization(tmp_path: Path) -> None:
    """Benchmark rows round-trip through JSON and CSV."""
    rows = [
        {
            "device": "cpu",
            "solver_mode": "unavailable",
            "num_envs": 1,
            "sim_fps": 0.0,
            "total_env_steps_per_sec": 0.0,
            "step_ms": 0.0,
            "realtime_factor": 0.0,
            "vram_peak_mb": 0.0,
            "git_sha": "test",
            "status": "newton_missing",
        }
    ]
    json_path = tmp_path / "bench.json"
    csv_path = tmp_path / "bench.csv"
    serialize_results(rows, json_path, csv_path)
    assert json_path.is_file()
    assert "newton_missing" in csv_path.read_text(encoding="utf-8")


def test_capture_module_does_not_import_viewer_at_import_time() -> None:
    """``capture.py`` keeps ViewerGL behind the recording path."""
    source = (SRC_DIR / "capture.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
    assert "newton.viewer" not in imported
    assert "newton" not in imported
