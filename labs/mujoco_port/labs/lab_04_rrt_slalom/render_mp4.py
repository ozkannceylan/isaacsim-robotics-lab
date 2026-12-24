"""Replay a Lab 4 recording with ViewerGL. Never imports ``mujoco.Renderer``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.ffmpeg_encode import encode_mp4  # noqa: E402
from shared.planning import OBSTACLES, SLALOM_WAYPOINTS  # noqa: E402

LAB4_LOOK_AT = np.array([0.50, 0.00, 0.45], dtype=np.float64)
LAB4_CAMERA_OFFSET = np.array([0.95, -1.05, 0.60], dtype=np.float64)


def _assert_wgl_safe() -> None:
    """Refuse mixed WGL backends in one process."""
    if "mujoco.renderer" in sys.modules:
        raise RuntimeError("WGL safety: mujoco.Renderer must not share a process with ViewerGL")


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


def lab4_camera_pose() -> tuple[np.ndarray, float, float]:
    """Frame the slalom table, boxes, and UR5e."""
    return camera_pose_from_lookat(LAB4_LOOK_AT + LAB4_CAMERA_OFFSET, LAB4_LOOK_AT)


def _show_scene_shapes(model: object) -> None:
    """Make unclassed obstacle/table/floor colliders visible in ViewerGL."""
    import newton

    flags = np.asarray(model.shape_flags.numpy(), dtype=np.int32)
    flags |= int(newton.ShapeFlags.VISIBLE)
    model.shape_flags.assign(flags)


def rendered_origin(model: object, state: object, viewer: object) -> np.ndarray:
    """Return the robot base where ViewerGL draws it: ``body_q + world_offsets``."""
    body_q = np.asarray(state.body_q.numpy(), dtype=np.float64)
    starts = np.asarray(model.body_world_start.numpy(), dtype=np.int32)
    origin = body_q[int(starts[0]), :3].copy()
    offsets = getattr(viewer, "world_offsets", None)
    if offsets is None:
        return origin
    visual = np.asarray(offsets.numpy() if hasattr(offsets, "numpy") else offsets, dtype=np.float64)
    if visual.ndim == 2 and visual.shape[0] >= 1:
        origin = origin + visual[0, :3]
    return origin


def box_wireframe(center: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the 12 edges of an axis-aligned box."""
    c = np.asarray(center, dtype=np.float64).reshape(3)
    h = np.asarray(half, dtype=np.float64).reshape(3)
    corners = np.array(
        [
            [c[0] - h[0], c[1] - h[1], c[2] - h[2]],
            [c[0] + h[0], c[1] - h[1], c[2] - h[2]],
            [c[0] + h[0], c[1] + h[1], c[2] - h[2]],
            [c[0] - h[0], c[1] + h[1], c[2] - h[2]],
            [c[0] - h[0], c[1] - h[1], c[2] + h[2]],
            [c[0] + h[0], c[1] - h[1], c[2] + h[2]],
            [c[0] + h[0], c[1] + h[1], c[2] + h[2]],
            [c[0] - h[0], c[1] + h[1], c[2] + h[2]],
        ],
        dtype=np.float64,
    )
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    starts = np.stack([corners[a] for a, _ in edges], axis=0)
    ends = np.stack([corners[b] for _, b in edges], axis=0)
    return starts, ends


def render_recording(record: Path, output: Path, width: int = 960, height: int = 540) -> Path:
    """Replay recorded Lab 4 states through ViewerGL."""
    _assert_wgl_safe()
    data = np.load(record)
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    path_xyz = np.asarray(data["path_xyz"], dtype=np.float64) if "path_xyz" in data.files else None
    try:
        import warp as wp
        from newton.viewer import ViewerGL
        from shared.lab34_runtime import NewtonFileSim
        from shared.runtime import require_cuda
        from shared.scenes import build_ur5e_robotiq_scene
    except Exception as exc:
        raise RuntimeError(f"Lab 4 MP4 render needs Newton ViewerGL. Import failed: {exc}") from exc

    bundle = build_ur5e_robotiq_scene(with_obstacles=True)
    try:
        require_cuda()
        device = "cuda"
    except RuntimeError:
        device = "newton-cpu"
    sim = NewtonFileSim(bundle, device=device)
    _show_scene_shapes(sim.newton_model)
    try:
        viewer = ViewerGL(width=width, height=height, headless=True)
    except Exception as exc:
        raise RuntimeError(f"ViewerGL could not open a GL context: {exc}") from exc
    if hasattr(viewer, "set_model"):
        viewer.set_model(sim.newton_model)
    sim.reset(qpos[0])
    origin = rendered_origin(sim.newton_model, sim.state_0, viewer)
    cam_pos, pitch, yaw = lab4_camera_pose()
    cam_pos, pitch, yaw = camera_pose_from_lookat(cam_pos + origin, LAB4_LOOK_AT + origin)
    if hasattr(viewer, "set_camera"):
        viewer.set_camera(pos=wp.vec3(*[float(v) for v in cam_pos]), pitch=pitch, yaw=yaw)
    line_device = str(getattr(viewer, "device", sim.newton_model.device))
    box_starts = []
    box_ends = []
    for obs in OBSTACLES:
        starts, ends = box_wireframe(np.asarray(obs.position) + origin, np.asarray(obs.half_extents))
        box_starts.append(starts)
        box_ends.append(ends)
    frames: list[np.ndarray] = []
    dt = float(np.asarray(data["dt"]).reshape(-1)[0])
    stride = max(int(round(1.0 / (30.0 * dt))), 1)
    try:
        for i in range(0, qpos.shape[0], stride):
            sim.reset(qpos[i])
            viewer.begin_frame(i * dt)
            viewer.log_state(sim.state_0)
            if hasattr(viewer, "log_lines"):
                ls = np.concatenate(box_starts, axis=0).astype(np.float32)
                le = np.concatenate(box_ends, axis=0).astype(np.float32)
                colors = np.tile(np.array([[0.90, 0.25, 0.20]], dtype=np.float32), (ls.shape[0], 1))
                viewer.log_lines(
                    "obstacle_wires",
                    wp.array(ls, dtype=wp.vec3, device=line_device),
                    wp.array(le, dtype=wp.vec3, device=line_device),
                    wp.array(colors, dtype=wp.vec3, device=line_device),
                    width=0.005,
                )
                if path_xyz is not None and path_xyz.shape[0] >= 2:
                    p = path_xyz + origin.reshape(1, 3)
                    viewer.log_lines(
                        "rrt_path",
                        wp.array(p[:-1].astype(np.float32), dtype=wp.vec3, device=line_device),
                        wp.array(p[1:].astype(np.float32), dtype=wp.vec3, device=line_device),
                        wp.array(
                            np.tile(np.array([[0.20, 0.85, 0.35]], dtype=np.float32), (p.shape[0] - 1, 1)),
                            dtype=wp.vec3,
                            device=line_device,
                        ),
                        width=0.006,
                    )
                wp_pts = np.stack(SLALOM_WAYPOINTS, axis=0) + origin.reshape(1, 3)
                if wp_pts.shape[0] >= 2:
                    viewer.log_lines(
                        "slalom_waypoints",
                        wp.array(wp_pts[:-1].astype(np.float32), dtype=wp.vec3, device=line_device),
                        wp.array(wp_pts[1:].astype(np.float32), dtype=wp.vec3, device=line_device),
                        wp.array(
                            np.tile(np.array([[0.20, 0.45, 0.95]], dtype=np.float32), (wp_pts.shape[0] - 1, 1)),
                            dtype=wp.vec3,
                            device=line_device,
                        ),
                        width=0.004,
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
        raise RuntimeError("No frames captured from the Lab 4 recording")
    encode_mp4(frames, output, prefix="lab04_frames_")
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
