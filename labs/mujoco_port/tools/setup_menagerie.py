#!/usr/bin/env python3
"""Sparse-clone pinned MuJoCo Menagerie robots into gitignored ``third_party/``."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
PINNED_SHA = "0b8773ab17a2472e819ac366cd9f73d4df352435"
SPARSE_DIRS = ("universal_robots_ur5e", "robotiq_2f85", "unitree_g1")
REQUIRED_XML = (
    Path("universal_robots_ur5e") / "ur5e.xml",
    Path("robotiq_2f85") / "2f85.xml",
    Path("unitree_g1") / "g1.xml",
)
MESH_SUFFIXES = {".obj", ".stl", ".msh", ".ply"}

REPO_ROOT = Path(__file__).resolve().parents[3]


def default_dest() -> Path:
    """Return ``MENAGERIE_DIR`` or ``<repo>/third_party/mujoco_menagerie``."""
    env = os.environ.get("MENAGERIE_DIR")
    return Path(env).expanduser().resolve() if env else (REPO_ROOT / "third_party" / "mujoco_menagerie")


def third_party_is_gitignored(repo_root: Path = REPO_ROOT) -> bool:
    """Return True if the repo ``.gitignore`` ignores ``third_party/``."""
    gitignore = repo_root / ".gitignore"
    if not gitignore.is_file():
        return False
    for raw in gitignore.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line in {"third_party/", "third_party", "/third_party/", "/third_party"}:
            return True
    return False


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    """Run a git command and raise on failure."""
    subprocess.run(cmd, cwd=None if cwd is None else str(cwd), check=True)


def check_menagerie(dest: Path) -> list[str]:
    """Return missing required XML or mesh paths under ``dest``."""
    missing: list[str] = []
    if not dest.is_dir():
        return [str(dest)]
    for rel in REQUIRED_XML:
        xml_path = dest / rel
        if not xml_path.is_file():
            missing.append(str(xml_path))
            continue
        assets = xml_path.parent / "assets"
        if not assets.is_dir():
            missing.append(str(assets))
            continue
        meshes = [p for p in assets.rglob("*") if p.suffix.lower() in MESH_SUFFIXES]
        if not meshes:
            missing.append(f"{assets} (no mesh files)")
    return missing


def clone_menagerie(dest: Path, sha: str | None) -> None:
    """Sparse-clone Menagerie into ``dest`` and optionally pin ``sha``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not (dest / ".git").is_dir():
        raise RuntimeError(f"{dest} exists and is not a git checkout")
    if not dest.exists():
        _run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--sparse",
                MENAGERIE_URL,
                str(dest),
            ]
        )
    _run(["git", "sparse-checkout", "set", "--cone", *SPARSE_DIRS], cwd=dest)
    if sha:
        _run(["git", "fetch", "--depth", "1", "origin", sha], cwd=dest)
        _run(["git", "checkout", "--detach", sha], cwd=dest)
    else:
        _run(["git", "checkout"], cwd=dest)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=None, help="Override clone destination")
    parser.add_argument("--check", action="store_true", help="Validate files without network")
    parser.add_argument("--unpinned", action="store_true", help="Skip the pinned commit SHA")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Clone or validate the Menagerie sparse checkout."""
    args = parse_args(argv)
    if not third_party_is_gitignored():
        print("third_party/ is not gitignored; refusing to clone Menagerie assets", file=sys.stderr)
        return 2
    dest = (args.dest or default_dest()).resolve()
    if args.check:
        missing = check_menagerie(dest)
        if missing:
            print("Menagerie check failed:")
            for item in missing:
                print(f"  missing {item}")
            return 1
        print(f"Menagerie check passed: {dest}")
        return 0
    sha = None if args.unpinned else PINNED_SHA
    clone_menagerie(dest, sha)
    missing = check_menagerie(dest)
    if missing:
        print("Clone finished but required files are missing:", file=sys.stderr)
        for item in missing:
            print(f"  missing {item}", file=sys.stderr)
        return 1
    print(f"Menagerie ready at {dest} ({'unpinned' if sha is None else sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
