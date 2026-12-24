"""Replay a Lab 1 recording to MP4 in a ViewerGL-only process.

This module never imports ``mujoco.Renderer``. Tracking stays in ``run.py``.
Newton 1.9 ``ViewerGL.set_camera(pos, pitch, yaw)`` takes pitch and yaw in degrees.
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

LAB1_LOOK_AT = np.array([0.15, 0.15, 0.0], dtype=np.float64)
# Close-up offset from the look-at point. Distance is about 1.23 m.
LAB1_CAMERA_OFFSET = np.array([0.55, -0.85, 0.70], dtype=np.float64)


def _assert_wgl_safe() -> None:
    """Refuse to run if a GLFW MuJoCo renderer was imported in this process."""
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


def lab1_camera_pose() -> tuple[np.ndarray, float, float]:
    """Close-up camera over the Lab 1 square workspace."""
    return camera_pose_from_lookat(LAB1_LOOK_AT + LAB1_CAMERA_OFFSET, LAB1_LOOK_AT)


def square_wireframe_segments(corners: np.ndarray, z: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """Return the four square edges as line endpoints."""
    xy = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    verts = np.column_stack([xy, np.full(xy.shape[0], float(z))])
    starts = verts
    ends = np.roll(verts, -1, axis=0)
    return starts, ends


def line_arrays(
    starts: np.ndarray,
    ends: np.ndarray,
    colors: np.ndarray,
    device: str,
) -> tuple[object, object, object]:
    """Build ViewerGL line arrays on ``device``. ``wp.array`` otherwise defaults to CUDA."""
    import warp as wp

    return (
        wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3, device=device),
        wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3, device=device),
        wp.array(np.asarray(colors, dtype=np.float32), dtype=wp.vec3, device=device),
    )


def _show_unclassed_collision_shapes(model: object) -> None:
    """Make two-link collision capsules visible. Newton hides unclassified colliders."""
    import newton

    flags = np.asarray(model.shape_flags.numpy(), dtype=np.int32)
    flags |= int(newton.ShapeFlags.VISIBLE)
    model.shape_flags.assign(flags)


def render_recording(record: Path, output: Path, width: int = 960, height: int = 540) -> Path:
    """Replay ``record`` through Newton ViewerGL and encode an MP4."""
    _assert_wgl_safe()
    data = np.load(record)
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    corners = np.asarray(data["corners"], dtype=np.float64) if "corners" in data.files else None
    try:
        from newton.viewer import ViewerGL
        import warp as wp
        from shared.runtime import NewtonSim
        from shared.scenes import build_two_link_scene
    except Exception as exc:
        raise RuntimeError(
            "Lab 1 MP4 render needs Newton ViewerGL in a separate process. "
            f"Headless VM / missing GL failed with: {exc}"
        ) from exc

    bundle = build_two_link_scene(torque_mode=True)
    sim = NewtonSim(bundle, device="newton-cpu")
    _show_unclassed_collision_shapes(sim.newton_model)
    viewer = ViewerGL(width=width, height=height, headless=True)
    if hasattr(viewer, "set_model"):
        viewer.set_model(sim.newton_model)
    cam_pos, pitch, yaw = lab1_camera_pose()
    if hasattr(viewer, "set_camera"):
        viewer.set_camera(pos=wp.vec3(*[float(v) for v in cam_pos]), pitch=pitch, yaw=yaw)
    frames: list[np.ndarray] = []
    stride = max(int(round(1.0 / (30.0 * float(sim.dt)))), 1)
    starts = ends = None
    if corners is not None:
        starts, ends = square_wireframe_segments(corners)
    try:
        for i in range(0, qpos.shape[0], stride):
            sim.reset(qpos[i])
            viewer.begin_frame(i * sim.dt)
            viewer.log_state(sim.state_0)
            if starts is not None and hasattr(viewer, "log_lines"):
                colors = np.tile(np.array([[0.2, 0.85, 0.3]], dtype=np.float32), (starts.shape[0], 1))
                # ViewerGL.set_model switches viewer.device to model.device.
                # log_lines launches fill_line_vertex_data on that viewer device.
                device = str(getattr(viewer, "device", sim.newton_model.device))
                line_starts, line_ends, line_colors = line_arrays(starts, ends, colors, device)
                viewer.log_lines(
                    "square_wire",
                    line_starts,
                    line_ends,
                    line_colors,
                    width=0.008,
                )
            viewer.end_frame()
            frame = viewer.get_frame(render_ui=False)
            rgb = np.asarray(frame.numpy() if hasattr(frame, "numpy") else frame)
            if rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            frames.append(np.ascontiguousarray(rgb.astype(np.uint8)))
    except Exception as exc:
        raise RuntimeError(
            "ViewerGL capture failed. This VM may lack a usable GL context. "
            f"Original error: {exc}"
        ) from exc
    finally:
        if hasattr(viewer, "close"):
            viewer.close()
    if not frames:
        raise RuntimeError("No frames captured from the Lab 1 recording")
    encode_mp4(frames, output, prefix="lab01_frames_")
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
