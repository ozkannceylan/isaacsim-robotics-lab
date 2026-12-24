"""MuJoCo-to-Newton port of the UR5e cube, force-table, and slalom labs."""

from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = LAB_DIR / "models"
MEDIA_DIR = LAB_DIR / "media"

__all__ = ["LAB_DIR", "MODELS_DIR", "MEDIA_DIR"]
