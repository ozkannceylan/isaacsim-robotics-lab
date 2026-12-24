#!/usr/bin/env python3
"""Verify the Kit-less Newton / MuJoCo Phase 1 runtime."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from setup_menagerie import check_menagerie, default_dest  # noqa: E402


def _version(mod_name: str) -> str:
    """Import a module and return its version string."""
    module = importlib.import_module(mod_name)
    return str(getattr(module, "__version__", "unknown"))


def check_env() -> dict[str, object]:
    """Collect environment facts. Hard failures raise ``RuntimeError``."""
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "python_ok": sys.version_info[:2] == (3, 12),
        "backend": "cpu-ci" if not _cuda_available() else "cuda",
    }
    if sys.version_info < (3, 12):
        raise RuntimeError(f"Python 3.12+ required, got {sys.version}")
    report["mujoco"] = _version("mujoco")
    try:
        report["newton"] = _version("newton")
    except ImportError as exc:
        raise RuntimeError(f"newton is required: {exc}") from exc
    try:
        report["mujoco_warp"] = _version("mujoco_warp")
    except ImportError as exc:
        raise RuntimeError(f"mujoco_warp is required: {exc}") from exc
    report["warp_cuda"] = _cuda_available()
    try:
        importlib.import_module("osqp")
        report["osqp"] = "present"
    except ImportError:
        report["osqp"] = "missing (optional in Phase 1, required for Lab 8)"
    dest = default_dest()
    missing = check_menagerie(dest)
    report["menagerie_dir"] = str(dest)
    report["menagerie_ok"] = not missing
    if missing:
        report["menagerie_missing"] = missing
    return report


def _cuda_available() -> bool:
    """Return True if Warp can see a CUDA device."""
    try:
        import warp as wp

        return bool(wp.is_cuda_available())
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    """Print the environment report and return a process status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        report = check_env()
    except Exception as exc:
        print(f"check_env failed: {exc}", file=sys.stderr)
        return 1
    for key, value in report.items():
        print(f"{key}: {value}")
    if not report["python_ok"]:
        print("warning: expected Python 3.12", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
