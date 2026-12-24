"""Configurable ffmpeg MP4 encoding for Lab 1 and Lab 2 ViewerGL replay."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def is_windows() -> bool:
    """Return True when ffmpeg shims must be launched through ``cmd /c``."""
    return os.name == "nt"


def resolve_ffmpeg_bin(ffmpeg_bin: str | None = None) -> str:
    """Return the ffmpeg executable from the argument, ``FFMPEG_BIN``, or ``ffmpeg``."""
    if ffmpeg_bin:
        return str(ffmpeg_bin)
    return os.environ.get("FFMPEG_BIN", "ffmpeg")


def resolve_ffmpeg_codec(codec: str | None = None) -> str:
    """Return the video codec from the argument, ``FFMPEG_CODEC``, or ``libx264``."""
    if codec:
        return str(codec)
    return os.environ.get("FFMPEG_CODEC", "libx264")


def ffmpeg_command(
    frames_pattern: Path,
    output: Path,
    fps: int = 30,
    ffmpeg_bin: str | None = None,
    codec: str | None = None,
) -> list[str]:
    """Build the ffmpeg argv, routing Windows ``.cmd`` / ``.bat`` shims through ``cmd /c``."""
    binary = resolve_ffmpeg_bin(ffmpeg_bin)
    cmd = [
        binary,
        "-y",
        "-framerate",
        str(int(fps)),
        "-i",
        str(frames_pattern),
        "-c:v",
        resolve_ffmpeg_codec(codec),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    lowered = binary.lower()
    if is_windows() and (lowered.endswith(".cmd") or lowered.endswith(".bat")):
        return ["cmd", "/c", *cmd]
    return cmd


def encode_mp4(
    frames: list[np.ndarray],
    output: Path,
    fps: int = 30,
    ffmpeg_bin: str | None = None,
    codec: str | None = None,
    prefix: str = "lab_frames_",
) -> None:
    """Write RGB frames to an MP4 with a configurable ffmpeg binary and codec."""
    from PIL import Image

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        tmp_dir = Path(tmp)
        for i, rgb in enumerate(frames):
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(tmp_dir / f"frame_{i:05d}.png")
        cmd = ffmpeg_command(
            tmp_dir / "frame_%05d.png",
            output,
            fps=fps,
            ffmpeg_bin=ffmpeg_bin,
            codec=codec,
        )
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError as exc:
            binary = resolve_ffmpeg_bin(ffmpeg_bin)
            raise RuntimeError(
                f"ffmpeg was not found ({binary!r}). Install ffmpeg, or set FFMPEG_BIN "
                "to the full path of ffmpeg.exe. On Windows, .cmd/.bat shims are launched "
                "through cmd /c. CapCut builds may need FFMPEG_CODEC=h264_nvenc."
            ) from exc
