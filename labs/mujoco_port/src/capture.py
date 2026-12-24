"""Headless Newton ViewerGL capture, HUD overlay, and camera framing helpers.

``ViewerGL`` is imported only when a recording is actually requested.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from runtime import DEFAULT_SPACING

DEJAVU_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


@lru_cache(maxsize=8)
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
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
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
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)


def camera_from_points(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Frame a camera from a point cloud, typically Newton ``body_q`` positions.

    Args:
        points: World positions, shape ``(N, 3)``.

    Returns:
        Camera position ``(3,)``, pitch in degrees, yaw in degrees.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        raise ValueError("camera_from_points needs at least one point")
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    extent = float(max(np.max(maxs - mins), 0.9))
    # N=1 keeps the tighter 1.55 framing. Multi-env grids pull back so the
    # leftmost and rightmost corner robots stay inside the 960x540 frame.
    dist = (1.55 * extent + 1.0) if extent <= 1.8 else (2.00 * extent + 1.4)
    pos = center + np.array([0.72 * dist, -0.78 * dist, 0.48 * dist], dtype=np.float64)
    look = center - pos
    yaw = float(np.degrees(np.arctan2(look[1], look[0])))
    horiz = float(np.hypot(look[0], look[1]))
    pitch = float(np.degrees(np.arctan2(look[2], max(horiz, 1e-6))))
    return pos, pitch, yaw


def body_positions_from_state(state: Any) -> np.ndarray | None:
    """Extract ``(N, 3)`` body positions from a Newton state, or None."""
    body_q = getattr(state, "body_q", None)
    if body_q is None:
        return None
    raw = body_q.numpy() if hasattr(body_q, "numpy") else np.asarray(body_q)
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] >= 3:
        return array[:, :3]
    flat = array.reshape(-1)
    if flat.size % 7 != 0:
        return None
    return flat.reshape(-1, 7)[:, :3]


def grid_camera_pose(
    num_envs: int,
    spacing: tuple[float, float, float] = DEFAULT_SPACING,
    look_z: float = 0.35,
) -> tuple[np.ndarray, float, float]:
    """Auto-frame a square-ish grid when body positions are not available yet.

    Returns:
        Camera position ``(3,)``, pitch in degrees, yaw in degrees.
    """
    cols = int(np.ceil(np.sqrt(max(num_envs, 1))))
    rows = int(np.ceil(max(num_envs, 1) / cols))
    # Newton replicate centers the grid, so N=16 at 1.4 m spans [-2.1, 2.1].
    corners = []
    for row in range(rows):
        for col in range(cols):
            x = (col - 0.5 * (cols - 1)) * spacing[0]
            y = (row - 0.5 * (rows - 1)) * spacing[1]
            corners.append([x - 0.7, y - 0.7, look_z - 0.2])
            corners.append([x + 0.7, y + 0.7, look_z + 0.6])
    return camera_from_points(np.asarray(corners, dtype=np.float64))


def repo_root() -> Path | None:
    """Return the git repository root, or None when git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
        )
        return Path(out.decode("utf-8").strip()).resolve()
    except Exception:
        return Path(__file__).resolve().parents[3]


def validate_record_dir(record_dir: Path, overwrite: bool = False) -> Path:
    """Refuse recordings inside the repo and stale frame sequences.

    Args:
        record_dir: Destination directory.
        overwrite: Allow an existing ``frame_*.png`` sequence to be replaced.

    Returns:
        Resolved record directory.
    """
    resolved = Path(record_dir).expanduser().resolve()
    root = repo_root()
    if root is not None and (resolved == root or root in resolved.parents):
        raise ValueError(f"--record-dir must be outside the repository, got {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    stale = sorted(resolved.glob("frame_*.png"))
    if stale and not overwrite:
        raise FileExistsError(
            f"{resolved} already contains {len(stale)} frame PNGs; pass --overwrite to replace them"
        )
    if overwrite:
        for path in stale:
            path.unlink()
    return resolved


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
        spacing: tuple[float, float, float] = DEFAULT_SPACING,
        overwrite: bool = False,
    ) -> None:
        self.record_dir = validate_record_dir(record_dir, overwrite=overwrite)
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
        self._frame_buffer = None
        self._camera_locked = False

    def _ensure_viewer(self, model: Any) -> Any:
        """Create the headless ViewerGL on first use."""
        if self._viewer is not None:
            return self._viewer
        from newton.viewer import ViewerGL
        import warp as wp

        viewer = ViewerGL(width=self.width, height=self.height, headless=True)
        if hasattr(viewer, "set_model"):
            viewer.set_model(model)
        self._apply_camera(viewer, None)
        self._viewer = viewer
        self._model = model
        return viewer

    def _apply_camera(self, viewer: Any, state: Any | None) -> None:
        """Point the camera at the current body bounding box."""
        import warp as wp

        points = body_positions_from_state(state) if state is not None else None
        if points is None or points.size == 0:
            cam_pos, pitch, yaw = grid_camera_pose(self.num_envs, self.spacing)
        else:
            cam_pos, pitch, yaw = camera_from_points(points)
        if hasattr(viewer, "set_camera"):
            viewer.set_camera(pos=wp.vec3(*[float(v) for v in cam_pos]), pitch=pitch, yaw=yaw)

    def _wp_vec3(self, values: np.ndarray, device: Any) -> Any:
        """Convert an ``(N, 3)`` array to ``wp.array(dtype=wp.vec3)``."""
        import warp as wp

        array = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1, 3))
        return wp.array(array, dtype=wp.vec3, device=device)

    def _wp_float(self, values: np.ndarray, device: Any) -> Any:
        """Convert a 1D float array to a Warp array."""
        import warp as wp

        array = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1))
        return wp.array(array, dtype=wp.float32, device=device)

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
        if not self._camera_locked:
            self._apply_camera(viewer, state)
            self._camera_locked = True
        device = getattr(viewer, "device", None) or getattr(model, "device", "cpu")
        viewer.begin_frame(float(sim_time))
        viewer.log_state(state)
        if cube_center is not None and cube_side is not None:
            starts, ends = cube_wireframe_segments(cube_center, cube_side)
            colors = np.tile(np.array([[0.2, 0.85, 0.3]], dtype=np.float32), (starts.shape[0], 1))
            viewer.log_lines(
                "cube_wire",
                self._wp_vec3(starts, device),
                self._wp_vec3(ends, device),
                self._wp_vec3(colors, device),
                width=0.006,
            )
        if trail:
            pts = np.asarray(trail, dtype=np.float64).reshape(-1, 3)
            if pts.shape[0] >= 2:
                starts = pts[:-1]
                ends = pts[1:]
                colors = np.tile(np.array([[1.0, 0.2, 0.2]], dtype=np.float32), (starts.shape[0], 1))
                viewer.log_lines(
                    "ee_trail",
                    self._wp_vec3(starts, device),
                    self._wp_vec3(ends, device),
                    self._wp_vec3(colors, device),
                    width=0.004,
                )
        if force_arrow is not None:
            start, end = force_arrow
            viewer.log_lines(
                "force_arrow",
                self._wp_vec3(np.asarray(start).reshape(1, 3), device),
                self._wp_vec3(np.asarray(end).reshape(1, 3), device),
                self._wp_vec3(np.array([[1.0, 0.85, 0.1]], dtype=np.float32), device),
                width=0.008,
            )
        if target_point is not None:
            viewer.log_points(
                "target_point",
                self._wp_vec3(np.asarray(target_point).reshape(1, 3), device),
                radii=self._wp_float(np.array([0.012], dtype=np.float32), device),
                colors=self._wp_vec3(np.array([[1.0, 0.9, 0.1]], dtype=np.float32), device),
            )
        viewer.end_frame()
        if self._frame_buffer is None:
            frame = viewer.get_frame(render_ui=False)
            self._frame_buffer = frame
        else:
            frame = viewer.get_frame(output=self._frame_buffer, render_ui=False)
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
    backend = str(kwargs.get("backend", "newton"))
    if backend != "newton":
        print("Recording needs the Newton ViewerGL backend; continuing without frames.")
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
