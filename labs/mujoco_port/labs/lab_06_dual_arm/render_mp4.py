"""Replay a Lab 6 recording with ViewerGL. Never imports ``mujoco.Renderer``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from shared.ffmpeg_encode import encode_mp4  # noqa: E402
from shared.viewer_replay import rendered_origin, show_scene_shapes  # noqa: E402

LAB6_LOOK_AT = np.array([0.50, 0.00, 0.35], dtype=np.float64)
LAB6_CAMERA_OFFSET = np.array([0.10, -1.55, 0.85], dtype=np.float64)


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


def lab6_camera_pose() -> tuple[np.ndarray, float, float]:
    """Frame both arms and the carried box without clipping."""
    return camera_pose_from_lookat(LAB6_LOOK_AT + LAB6_CAMERA_OFFSET, LAB6_LOOK_AT)


def render_recording(record: Path, output: Path, width: int = 960, height: int = 540) -> Path:
    """Replay recorded Lab 6 states through ViewerGL."""
    _assert_wgl_safe()
    data = np.load(record)
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    try:
        import warp as wp
        from newton.viewer import ViewerGL
        from shared.lab34_runtime import NewtonFileSim
        from shared.runtime import require_cuda
        from shared.scenes import build_lab6_dual_scene
    except Exception as exc:
        raise RuntimeError(f"Lab 6 MP4 render needs Newton ViewerGL. Import failed: {exc}") from exc

    bundle = build_lab6_dual_scene()
    try:
        require_cuda()
        device = "cuda"
    except RuntimeError:
        device = "newton-cpu"
    sim = NewtonFileSim(bundle, device=device)
    show_scene_shapes(sim.newton_model)
    try:
        viewer = ViewerGL(width=width, height=height, headless=True)
    except Exception as exc:
        raise RuntimeError(f"ViewerGL could not open a GL context: {exc}") from exc
    if hasattr(viewer, "set_model"):
        viewer.set_model(sim.newton_model)
    sim.reset(qpos[0])
    origin = rendered_origin(sim.newton_model, sim.state_0, viewer)
    cam_pos, pitch, yaw = lab6_camera_pose()
    cam_pos, pitch, yaw = camera_pose_from_lookat(cam_pos + origin, LAB6_LOOK_AT + origin)
    if hasattr(viewer, "set_camera"):
        viewer.set_camera(pos=wp.vec3(*[float(v) for v in cam_pos]), pitch=pitch, yaw=yaw)
    frames: list[np.ndarray] = []
    dt = float(np.asarray(data["dt"]).reshape(-1)[0])
    stride = max(int(round(1.0 / (30.0 * dt))), 1)
    try:
        for i in range(0, qpos.shape[0], stride):
            sim.reset(qpos[i])
            viewer.begin_frame(i * dt)
            viewer.log_state(sim.state_0)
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
        raise RuntimeError("No frames captured from the Lab 6 recording")
    encode_mp4(frames, output, prefix="lab06_frames_")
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
