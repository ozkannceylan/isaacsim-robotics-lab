"""Replay a Lab 2 recording with ViewerGL and per-env cube wireframes.

This process never imports ``mujoco.Renderer``. Tracking stays in ``run.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.ffmpeg_encode import encode_mp4  # noqa: E402

LAB2_N1_LOOK_AT = np.array([0.15, 0.10, 0.40], dtype=np.float64)
# About 1.46 m from the look-at point, inside the requested 1.2-1.8 m band.
LAB2_N1_CAMERA_OFFSET = np.array([0.80, -1.00, 0.55], dtype=np.float64)
VIEW_FOV_DEG = 45.0


def _assert_wgl_safe() -> None:
    """Refuse mixed WGL backends in one process."""
    if "mujoco.renderer" in sys.modules:
        raise RuntimeError("WGL safety: mujoco.Renderer must not share a process with ViewerGL")


def cube_wireframe_segments(center: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the 12 cube edge endpoints."""
    half = 0.5 * float(side)
    offsets = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=np.float64,
    )
    verts = offsets + np.asarray(center, dtype=np.float64).reshape(1, 3)
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    starts = np.stack([verts[a] for a, _ in edges], axis=0)
    ends = np.stack([verts[b] for _, b in edges], axis=0)
    return starts, ends


def env_origins(num_envs: int, spacing: tuple[float, float, float]) -> np.ndarray:
    """Newton replicate grid origins, centered like ``ModelBuilder.replicate``."""
    cols = int(np.ceil(np.sqrt(max(num_envs, 1))))
    rows = int(np.ceil(max(num_envs, 1) / cols))
    origins = []
    for row in range(rows):
        for col in range(cols):
            if len(origins) >= num_envs:
                break
            x = (col - 0.5 * (cols - 1)) * spacing[0]
            y = (row - 0.5 * (rows - 1)) * spacing[1]
            origins.append([x, y, 0.0])
    return np.asarray(origins, dtype=np.float64)


def camera_pose_from_lookat(pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return camera position, pitch deg, yaw deg for Newton ``set_camera``."""
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
    target_arr = np.asarray(target, dtype=np.float64).reshape(3)
    front = target_arr - pos_arr
    norm = float(np.linalg.norm(front))
    if norm < 1e-9:
        raise ValueError("camera position and look-at target must differ")
    front = front / norm
    pitch = float(np.degrees(np.arcsin(np.clip(front[2], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(front[1], front[0])))
    return pos_arr, pitch, yaw


def _points_fit_frame(
    points: np.ndarray,
    cam_pos: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    fov_deg: float,
    margin: float = 0.90,
) -> bool:
    """Return True if every point projects inside the frame with margin."""
    front = target - cam_pos
    front = front / max(float(np.linalg.norm(front)), 1e-9)
    up_world = np.array([0.0, 0.0, 1.0])
    right = np.cross(front, up_world)
    if float(np.linalg.norm(right)) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right = right / float(np.linalg.norm(right))
    up = np.cross(right, front)
    up = up / float(np.linalg.norm(up))
    rel = points - cam_pos.reshape(1, 3)
    depth = rel @ front
    if np.any(depth <= 0.05):
        return False
    x_cam = rel @ right
    y_cam = rel @ up
    tan_v = float(np.tan(np.radians(fov_deg) * 0.5)) * margin
    tan_h = tan_v * (float(width) / float(height))
    return bool(np.all(np.abs(x_cam) <= tan_h * depth) and np.all(np.abs(y_cam) <= tan_v * depth))


def world_base_origins(model: object, state: object) -> np.ndarray:
    """Return each world's base-body XYZ from ``state.body_q``."""
    body_q = np.asarray(state.body_q.numpy(), dtype=np.float64)
    starts = np.asarray(model.body_world_start.numpy(), dtype=np.int32)
    origins = [body_q[int(starts[world]), :3] for world in range(int(model.world_count))]
    return np.asarray(origins, dtype=np.float64)


def rendered_world_origins(model: object, state: object, viewer: object) -> np.ndarray:
    """Return base origins where ViewerGL draws them.

    ``ModelBuilder.replicate`` already places worlds on the physics grid.
    ViewerGL ``set_model`` then adds ``world_offsets`` for display.
    ``log_lines`` does not apply those offsets, so cube wires must use the
    rendered positions.
    """
    origins = world_base_origins(model, state)
    offsets = getattr(viewer, "world_offsets", None)
    if offsets is None:
        return origins
    visual = np.asarray(offsets.numpy() if hasattr(offsets, "numpy") else offsets, dtype=np.float64)
    if visual.ndim != 2 or visual.shape[0] < origins.shape[0]:
        return origins
    return origins + visual[: origins.shape[0], :3]


def lab2_camera_pose(
    num_envs: int,
    spacing: tuple[float, float, float],
    width: int = 960,
    height: int = 540,
    origins: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Frame one UR5e tightly, or fit the rendered multi-world grid with margin."""
    if int(num_envs) <= 1:
        return camera_pose_from_lookat(LAB2_N1_LOOK_AT + LAB2_N1_CAMERA_OFFSET, LAB2_N1_LOOK_AT)
    if origins is None:
        origins = env_origins(int(num_envs), spacing)
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    robot_margin = 0.95
    points = []
    for origin in origins:
        for dx in (-robot_margin, robot_margin):
            for dy in (-robot_margin, robot_margin):
                for z in (0.0, 1.15):
                    points.append(origin + np.array([dx, dy, z], dtype=np.float64))
    pts = np.asarray(points, dtype=np.float64)
    target = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    offset_dir = np.array([0.55, -0.72, 0.42], dtype=np.float64)
    offset_dir = offset_dir / float(np.linalg.norm(offset_dir))
    lo, hi = 2.0, 40.0
    best = hi
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cam_pos = target + offset_dir * mid
        if _points_fit_frame(pts, cam_pos, target, width, height, VIEW_FOV_DEG):
            best = mid
            hi = mid
        else:
            lo = mid
    return camera_pose_from_lookat(target + offset_dir * best, target)


def render_recording(record: Path, output: Path, width: int = 960, height: int = 540) -> Path:
    """Replay recorded states through ViewerGL."""
    _assert_wgl_safe()
    data = np.load(record)
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    num_envs = int(np.asarray(data["num_envs"]).reshape(-1)[0])
    spacing = tuple(float(v) for v in np.asarray(data["spacing"]).reshape(-1)[:3])
    center = np.asarray(data["cube_center"], dtype=np.float64)
    side = float(np.asarray(data["cube_side"]).reshape(-1)[0])
    try:
        import warp as wp
        from newton.viewer import ViewerGL
        from labs.lab_02_ur5e_cube.run import NewtonBatchSim
        from shared.runtime import require_cuda
        from shared.scenes import build_ur5e_scene
    except Exception as exc:
        raise RuntimeError(
            "Lab 2 MP4 render needs Newton ViewerGL in a separate process. "
            f"Import failed: {exc}"
        ) from exc

    bundle = build_ur5e_scene(torque_mode=False)
    try:
        require_cuda()
        device = "cuda"
    except RuntimeError:
        device = "cpu"
    if device == "cuda":
        sim = NewtonBatchSim(bundle, num_envs=num_envs, device="cuda")
        model = sim.newton_model
    else:
        from shared.runtime import NewtonSim

        if num_envs != 1:
            raise RuntimeError("Newton CPU ViewerGL replay supports N=1 only")
        sim = NewtonSim(bundle, device="newton-cpu")
        model = sim.newton_model
    try:
        viewer = ViewerGL(width=width, height=height, headless=True)
    except Exception as exc:
        raise RuntimeError(
            "ViewerGL could not open a GL context on this machine. "
            f"Original error: {exc}"
        ) from exc
    if hasattr(viewer, "set_model"):
        viewer.set_model(model)
    if hasattr(sim, "num_envs"):
        sim.reset(qpos[0])
        state0 = sim.state_0
    else:
        sim.reset(qpos[0][0] if qpos[0].ndim == 2 else qpos[0])
        state0 = sim.state_0
    origins = rendered_world_origins(model, state0, viewer)
    cam_pos, pitch, yaw = lab2_camera_pose(
        num_envs, spacing, width=width, height=height, origins=origins  # type: ignore[arg-type]
    )
    if hasattr(viewer, "set_camera"):
        viewer.set_camera(pos=wp.vec3(*[float(v) for v in cam_pos]), pitch=pitch, yaw=yaw)
    starts, ends = cube_wireframe_segments(center, side)
    line_device = str(getattr(viewer, "device", model.device))
    frames: list[np.ndarray] = []
    dt = float(np.asarray(data["dt"]).reshape(-1)[0])
    stride = max(int(round(1.0 / (30.0 * dt))), 1)
    try:
        for i in range(0, qpos.shape[0], stride):
            q_i = qpos[i]
            if hasattr(sim, "num_envs"):
                sim.reset(q_i)
                state = sim.state_0
            else:
                sim.reset(q_i[0] if q_i.ndim == 2 else q_i)
                state = sim.state_0
            viewer.begin_frame(i * dt)
            viewer.log_state(state)
            line_starts = []
            line_ends = []
            for origin in origins:
                line_starts.append(starts + origin.reshape(1, 3))
                line_ends.append(ends + origin.reshape(1, 3))
            ls = np.concatenate(line_starts, axis=0).astype(np.float32)
            le = np.concatenate(line_ends, axis=0).astype(np.float32)
            colors = np.tile(np.array([[0.2, 0.85, 0.3]], dtype=np.float32), (ls.shape[0], 1))
            viewer.log_lines(
                "cube_wire",
                wp.array(ls, dtype=wp.vec3, device=line_device),
                wp.array(le, dtype=wp.vec3, device=line_device),
                wp.array(colors, dtype=wp.vec3, device=line_device),
                width=0.006,
            )
            viewer.end_frame()
            frame = viewer.get_frame(render_ui=False)
            rgb = np.asarray(frame.numpy() if hasattr(frame, "numpy") else frame)
            if rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            frames.append(np.ascontiguousarray(rgb.astype(np.uint8)))
    except Exception as exc:
        raise RuntimeError(f"ViewerGL capture failed: {exc}") from exc
    finally:
        if hasattr(viewer, "close"):
            viewer.close()
    if not frames:
        raise RuntimeError("No frames captured from the Lab 2 recording")
    encode_mp4(frames, output, prefix="lab02_frames_")
    return Path(output)


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    path = render_recording(args.record, args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
