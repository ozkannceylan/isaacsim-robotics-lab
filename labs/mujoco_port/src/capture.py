"""Headless Newton ViewerGL capture, HUD overlay, and camera framing helpers.

``ViewerGL`` is imported only when a recording is actually requested.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEJAVU_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


def load_hud_font(size: int = 18) -> ImageFont.ImageFont:
    """Load DejaVu when available, otherwise Pillow's default bitmap font."""
    for candidate in DEJAVU_CANDIDATES:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def warp_frame_to_rgb(frame: Any) -> np.ndarray:
    """Convert a ViewerGL Warp frame to a contiguous ``HxWx3`` uint8 array."""
    if hasattr(frame, "numpy"):
        array = np.asarray(frame.numpy())
    else:
        array = np.asarray(frame)
    if array.ndim != 3:
        raise ValueError(f"Expected HxWxC frame, got shape {array.shape}")
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[-1] != 3:
        raise ValueError(f"Expected 3 or 4 channels, got shape {array.shape}")
    if array.dtype != np.uint8:
        peak = float(np.max(array)) if array.size else 1.0
        if peak <= 1.0:
            array = np.clip(array * 255.0, 0, 255)
        array = array.astype(np.uint8)
    return np.ascontiguousarray(array)


def draw_hud_overlay(
    rgb: np.ndarray,
    title: str,
    backend: str,
    device: str,
    num_envs: int,
    sim_time: float,
    metric_label: str,
    metric_value: str,
) -> np.ndarray:
    """Draw a compact status HUD onto an RGB frame.

    Args:
        rgb: ``HxWx3`` uint8 image.
        title: Demo title.
        backend: ``newton`` or ``mujoco``.
        device: Compute device string.
        num_envs: Environment count.
        sim_time: Simulation time in seconds.
        metric_label: Live metric name.
        metric_value: Formatted metric value.

    Returns:
        RGB image with the overlay applied.
    """
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image, mode="RGBA")
    font = load_hud_font(18)
    small = load_hud_font(15)
    lines = [
        title,
        f"backend={backend}  device={device}  N={num_envs}",
        f"t={sim_time:6.3f}s  {metric_label}={metric_value}",
    ]
    pad = 10
    line_h = 22
    box_h = pad * 2 + line_h * len(lines)
    box_w = min(image.width - 16, 520)
    draw.rectangle((8, 8, 8 + box_w, 8 + box_h), fill=(8, 12, 20, 180))
    y = 8 + pad
    for i, line in enumerate(lines):
        draw.text((18, y), line, fill=(240, 244, 255, 255), font=font if i == 0 else small)
        y += line_h
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def save_png(rgb: np.ndarray, path: Path) -> None:
    """Write an RGB frame to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path)


def grid_camera_pose(
    num_envs: int,
    spacing: tuple[float, float, float] = (1.8, 1.8, 0.0),
    look_z: float = 0.35,
) -> tuple[np.ndarray, float, float]:
    """Auto-frame a square-ish grid of replicated robots.

    Returns:
        Camera position ``(3,)``, pitch in degrees, yaw in degrees.
    """
    cols = int(np.ceil(np.sqrt(max(num_envs, 1))))
    rows = int(np.ceil(max(num_envs, 1) / cols))
    cx = 0.5 * (cols - 1) * spacing[0] + 0.35
    cy = 0.5 * (rows - 1) * spacing[1]
    extent = max(cols * spacing[0], rows * spacing[1], 1.2)
    pos = np.array([cx + 0.9 * extent, cy - 0.9 * extent, look_z + 0.75 * extent], dtype=np.float64)
    pitch = -28.0
    yaw = 135.0
    return pos, pitch, yaw


def write_camera_preview(
    record_dir: Path,
    rgb: np.ndarray,
    filename: str = "camera_preview.png",
) -> Path:
    """Save a single preview PNG used to sanity-check framing."""
    out = Path(record_dir) / filename
    save_png(rgb, out)
    return out


def cube_wireframe_segments(
    center: np.ndarray,
    side: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return start/end points for the 12 edges of an axis-aligned cube."""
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


class HeadlessRecorder:
    """Capture ViewerGL frames to ``frame_%05d.png`` under ``record_dir``."""

    def __init__(
        self,
        record_dir: Path,
        width: int = 960,
        height: int = 540,
        fps: int = 30,
        title: str = "mujoco_port",
        backend: str = "newton",
        device: str = "cpu",
        num_envs: int = 1,
        spacing: tuple[float, float, float] = (1.8, 1.8, 0.0),
    ) -> None:
        self.record_dir = Path(record_dir)
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.title = title
        self.backend = backend
        self.device = device
        self.num_envs = int(num_envs)
        self.spacing = spacing
        self.frame_index = 0
        self._viewer = None
        self._model = None
        self._state = None

    def _ensure_viewer(self, model: Any) -> Any:
        """Create the headless ViewerGL on first use."""
        if self._viewer is not None:
            return self._viewer
        from newton.viewer import ViewerGL
        import warp as wp

        viewer = ViewerGL(width=self.width, height=self.height, headless=True)
        if hasattr(viewer, "set_model"):
            viewer.set_model(model)
        cam_pos, pitch, yaw = grid_camera_pose(self.num_envs, self.spacing)
        if hasattr(viewer, "set_camera"):
            viewer.set_camera(pos=wp.vec3(*cam_pos.tolist()), pitch=pitch, yaw=yaw)
        self._viewer = viewer
        self._model = model
        return viewer

    def capture(
        self,
        model: Any,
        state: Any,
        sim_time: float,
        metric_label: str,
        metric_value: str,
        trail: Sequence[np.ndarray] | None = None,
        cube_center: np.ndarray | None = None,
        cube_side: float | None = None,
        target_point: np.ndarray | None = None,
        force_arrow: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Path:
        """Render one frame, draw the HUD, and save a PNG."""
        import warp as wp

        viewer = self._ensure_viewer(model)
        viewer.begin_frame(float(sim_time))
        viewer.log_state(state)
        if cube_center is not None and cube_side is not None:
            starts, ends = cube_wireframe_segments(cube_center, cube_side)
            colors = np.tile(np.array([[0.2, 0.85, 0.3]], dtype=np.float32), (starts.shape[0], 1))
            viewer.log_lines(
                "cube_wire",
                starts.astype(np.float32),
                ends.astype(np.float32),
                colors,
                width=0.006,
            )
        if trail:
            pts = np.asarray(trail, dtype=np.float64).reshape(-1, 3)
            if pts.shape[0] >= 2:
                starts = pts[:-1].astype(np.float32)
                ends = pts[1:].astype(np.float32)
                colors = np.tile(np.array([[1.0, 0.2, 0.2]], dtype=np.float32), (starts.shape[0], 1))
                viewer.log_lines("ee_trail", starts, ends, colors, width=0.004)
        if force_arrow is not None:
            start, end = force_arrow
            viewer.log_lines(
                "force_arrow",
                np.asarray(start, dtype=np.float32).reshape(1, 3),
                np.asarray(end, dtype=np.float32).reshape(1, 3),
                np.array([[1.0, 0.85, 0.1]], dtype=np.float32),
                width=0.008,
            )
        if target_point is not None:
            viewer.log_points(
                "target_point",
                np.asarray(target_point, dtype=np.float32).reshape(1, 3),
                radii=np.array([0.012], dtype=np.float32),
                colors=np.array([[1.0, 0.9, 0.1]], dtype=np.float32),
            )
        viewer.end_frame()
        frame = viewer.get_frame(render_ui=False)
        rgb = warp_frame_to_rgb(frame)
        rgb = draw_hud_overlay(
            rgb,
            title=self.title,
            backend=self.backend,
            device=self.device,
            num_envs=self.num_envs,
            sim_time=sim_time,
            metric_label=metric_label,
            metric_value=metric_value,
        )
        path = self.record_dir / f"frame_{self.frame_index:05d}.png"
        save_png(rgb, path)
        if self.frame_index == 0:
            write_camera_preview(self.record_dir, rgb)
        self.frame_index += 1
        return path

    def close(self) -> None:
        """Release the viewer if it exposes a close method."""
        viewer = self._viewer
        if viewer is not None and hasattr(viewer, "close"):
            try:
                viewer.close()
            except Exception:
                pass
        self._viewer = None


def maybe_create_recorder(
    record_dir: Path | None,
    **kwargs: Any,
) -> HeadlessRecorder | None:
    """Return a recorder only when ``record_dir`` is provided."""
    if record_dir is None:
        return None
    return HeadlessRecorder(Path(record_dir), **kwargs)


def encode_frames_ffmpeg(record_dir: Path, output_mp4: Path, fps: int = 30) -> None:
    """Encode ``frame_%05d.png`` with the documented ffmpeg settings."""
    import subprocess

    record_dir = Path(record_dir)
    output_mp4 = Path(output_mp4)
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(int(fps)),
        "-i",
        str(record_dir / "frame_%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True)
