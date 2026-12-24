"""Replay a Lab 1 recording to MP4 in a ViewerGL-only process.

This module never imports ``mujoco.Renderer``. Tracking stays in ``run.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))


def _assert_wgl_safe() -> None:
    """Refuse to run if a GLFW MuJoCo renderer was imported in this process."""
    if "mujoco.renderer" in sys.modules:
        raise RuntimeError("WGL safety: mujoco.Renderer must not share a process with ViewerGL")


def encode_mp4(frames: list[np.ndarray], output: Path, fps: int = 30) -> None:
    """Write H.264 MP4 frames with ffmpeg."""
    import subprocess
    import tempfile

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lab01_frames_") as tmp:
        tmp_dir = Path(tmp)
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(f"Pillow is required to write frames: {exc}") from exc
        for i, rgb in enumerate(frames):
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(tmp_dir / f"frame_{i:05d}.png")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(int(fps)),
            "-i",
            str(tmp_dir / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        subprocess.run(cmd, check=True)


def render_recording(record: Path, output: Path, width: int = 960, height: int = 540) -> Path:
    """Replay ``record`` through Newton ViewerGL and encode an MP4."""
    _assert_wgl_safe()
    data = np.load(record)
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    try:
        from newton.viewer import ViewerGL
        import newton
        import warp as wp
        from shared.runtime import NewtonSim
        from shared.scenes import build_two_link_scene
        from shared.floating_base import articulation_slices, mujoco_to_newton_qpos
    except Exception as exc:
        raise RuntimeError(
            "Lab 1 MP4 render needs Newton ViewerGL in a separate process. "
            f"Headless VM / missing GL failed with: {exc}"
        ) from exc

    bundle = build_two_link_scene(torque_mode=True)
    sim = NewtonSim(bundle, device="newton-cpu")
    viewer = ViewerGL(width=width, height=height, headless=True)
    if hasattr(viewer, "set_model"):
        viewer.set_model(sim.newton_model)
    frames: list[np.ndarray] = []
    slices = articulation_slices(bundle.mj_model)
    stride = max(int(round(1.0 / (30.0 * float(sim.dt)))), 1)
    try:
        for i in range(0, qpos.shape[0], stride):
            sim.reset(qpos[i])
            viewer.begin_frame(i * sim.dt)
            viewer.log_state(sim.state_0)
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
    encode_mp4(frames, output)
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
