"""Replay a Lab 3 recording with ViewerGL. Never imports ``mujoco.Renderer``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.ffmpeg_encode import encode_mp4  # noqa: E402

LAB3_LOOK_AT = np.array([0.42, 0.00, 0.38], dtype=np.float64)
LAB3_CAMERA_OFFSET = np.array([0.85, -0.95, 0.55], dtype=np.float64)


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


def lab3_camera_pose() -> tuple[np.ndarray, float, float]:
    """Frame the UR5e, Robotiq gripper, and table."""
    return camera_pose_from_lookat(LAB3_LOOK_AT + LAB3_CAMERA_OFFSET, LAB3_LOOK_AT)


def _show_scene_shapes(model: object) -> None:
    """Make unclassed table/floor colliders visible in ViewerGL."""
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


def render_recording(record: Path, output: Path, width: int = 960, height: int = 540) -> Path:
    """Replay recorded Lab 3 states through ViewerGL."""
    _assert_wgl_safe()
    data = np.load(record)
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    ee = np.asarray(data["ee"], dtype=np.float64) if "ee" in data.files else None
    try:
        import warp as wp
        from newton.viewer import ViewerGL
        from shared.lab34_runtime import NewtonFileSim
        from shared.runtime import require_cuda
        from shared.scenes import build_ur5e_robotiq_scene
    except Exception as exc:
        raise RuntimeError(f"Lab 3 MP4 render needs Newton ViewerGL. Import failed: {exc}") from exc

    bundle = build_ur5e_robotiq_scene(with_table=True)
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
    cam_pos, pitch, yaw = lab3_camera_pose()
    cam_pos = cam_pos + origin
    look = LAB3_LOOK_AT + origin
    cam_pos, pitch, yaw = camera_pose_from_lookat(cam_pos, look)
    if hasattr(viewer, "set_camera"):
        viewer.set_camera(pos=wp.vec3(*[float(v) for v in cam_pos]), pitch=pitch, yaw=yaw)
    line_device = str(getattr(viewer, "device", sim.newton_model.device))
    frames: list[np.ndarray] = []
    dt = float(np.asarray(data["dt"]).reshape(-1)[0])
    stride = max(int(round(1.0 / (30.0 * dt))), 1)
    try:
        for i in range(0, qpos.shape[0], stride):
            sim.reset(qpos[i])
            viewer.begin_frame(i * dt)
            viewer.log_state(sim.state_0)
            if ee is not None and hasattr(viewer, "log_lines") and i > 0:
                prev = ee[max(i - stride, 0)] + origin
                cur = ee[i] + origin
                starts = prev.reshape(1, 3).astype(np.float32)
                ends = cur.reshape(1, 3).astype(np.float32)
                colors = np.array([[0.95, 0.55, 0.15]], dtype=np.float32)
                viewer.log_lines(
                    "ee_trace",
                    wp.array(starts, dtype=wp.vec3, device=line_device),
                    wp.array(ends, dtype=wp.vec3, device=line_device),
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
        raise RuntimeError("No frames captured from the Lab 3 recording")
    encode_mp4(frames, output, prefix="lab03_frames_")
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
