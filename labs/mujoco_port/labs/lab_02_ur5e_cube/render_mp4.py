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


def encode_mp4(frames: list[np.ndarray], output: Path, fps: int = 30) -> None:
    """Encode RGB frames as H.264 yuv420p."""
    import subprocess
    import tempfile

    from PIL import Image

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lab02_frames_") as tmp:
        tmp_dir = Path(tmp)
        for i, rgb in enumerate(frames):
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(tmp_dir / f"frame_{i:05d}.png")
        subprocess.run(
            [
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
            ],
            check=True,
        )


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
    origins = env_origins(num_envs, spacing)  # type: ignore[arg-type]
    starts, ends = cube_wireframe_segments(center, side)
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
                wp.array(ls, dtype=wp.vec3),
                wp.array(le, dtype=wp.vec3),
                wp.array(colors, dtype=wp.vec3),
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
