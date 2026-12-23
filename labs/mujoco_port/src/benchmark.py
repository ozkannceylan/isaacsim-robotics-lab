"""Throughput sweep for Newton SolverMuJoCo across environment counts and devices."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from runtime import MODELS_DIR, build_newton_scene, newton_available, resolve_device

CSV_FIELDS = (
    "device",
    "solver_mode",
    "num_envs",
    "sim_fps",
    "total_env_steps_per_sec",
    "step_ms",
    "realtime_factor",
    "vram_peak_mb",
    "git_sha",
    "status",
)


def git_sha() -> str:
    """Return the current git SHA, or ``unknown`` when git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[3]),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def vram_peak_mb() -> float:
    """Best-effort peak VRAM reading in MiB."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    except Exception:
        pass
    try:
        import warp as wp

        mempool = getattr(wp, "get_mempool_used_mem_high", None)
        if callable(mempool):
            return float(mempool("cuda") / (1024.0 * 1024.0))
    except Exception:
        pass
    return 0.0


def serialize_results(rows: list[dict[str, Any]], json_path: Path, csv_path: Path) -> None:
    """Write benchmark rows to JSON and CSV."""
    json_path = Path(json_path)
    csv_path = Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def _synchronize(device: str) -> None:
    """Bracket timed regions with Warp synchronize when available."""
    try:
        import warp as wp

        wp.synchronize()
    except Exception:
        if device == "cuda":
            try:
                import torch

                torch.cuda.synchronize()
            except Exception:
                pass


def _is_oom(exc: BaseException) -> bool:
    """Return True when an exception looks like a CUDA/Warp OOM."""
    text = str(exc).lower()
    return any(token in text for token in ("out of memory", "oom", "cuda_error_out_of_memory"))


def run_one(
    num_envs: int,
    device: str,
    warmup: int = 50,
    timed: int = 500,
    dt: float = 0.002,
) -> dict[str, Any]:
    """Run one warmup+timed sweep entry."""
    sha = git_sha()
    solver_mode = "mujoco_cpu" if device == "cpu" else "mujoco_warp"
    row: dict[str, Any] = {
        "device": device,
        "solver_mode": solver_mode,
        "num_envs": int(num_envs),
        "sim_fps": 0.0,
        "total_env_steps_per_sec": 0.0,
        "step_ms": 0.0,
        "realtime_factor": 0.0,
        "vram_peak_mb": 0.0,
        "git_sha": sha,
        "status": "ok",
    }
    if not newton_available():
        row["status"] = "newton_missing"
        row["solver_mode"] = "unavailable"
        return row
    try:
        model, solver = build_newton_scene(
            MODELS_DIR / "ur5e.xml",
            num_envs=num_envs,
            device=device,
            use_cpu_solver=(device == "cpu"),
            add_ground=True,
        )
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        contacts = model.contacts() if hasattr(model, "contacts") else None
        for _ in range(warmup):
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
        _synchronize(device)
        t0 = time.perf_counter()
        for _ in range(timed):
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
        _synchronize(device)
        elapsed = time.perf_counter() - t0
        step_ms = 1000.0 * elapsed / max(timed, 1)
        sim_fps = timed / max(elapsed, 1e-9)
        row.update(
            {
                "sim_fps": float(sim_fps),
                "total_env_steps_per_sec": float(sim_fps * num_envs),
                "step_ms": float(step_ms),
                "realtime_factor": float((timed * dt) / max(elapsed, 1e-9)),
                "vram_peak_mb": float(vram_peak_mb()),
            }
        )
    except Exception as exc:
        row["status"] = "oom" if _is_oom(exc) else f"error:{type(exc).__name__}"
    return row


def run_benchmark(
    num_envs: list[int] | None = None,
    devices: list[str] | None = None,
    json_out: Path | None = None,
    csv_out: Path | None = None,
) -> list[dict[str, Any]]:
    """Sweep environment counts on CUDA (if present) and CPU."""
    counts = num_envs or [1, 16, 64, 256]
    if devices is None:
        devices = ["cpu"]
        if resolve_device("cuda") == "cuda":
            devices = ["cuda", "cpu"]
        else:
            print("CUDA unavailable; running CPU-only benchmark.")
    rows = []
    for device in devices:
        for count in counts:
            print(f"benchmark device={device} num_envs={count}")
            rows.append(run_one(count, device))
    lab_dir = Path(__file__).resolve().parent.parent
    json_path = Path(json_out) if json_out else lab_dir / "media" / "benchmark.json"
    csv_path = Path(csv_out) if csv_out else lab_dir / "media" / "benchmark.csv"
    serialize_results(rows, json_path, csv_path)
    print(json.dumps(rows, indent=2))
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the throughput benchmark."""
    parser = argparse.ArgumentParser(description="Newton SolverMuJoCo throughput sweep")
    parser.add_argument("--num-envs", default="1,16,64,256")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--csv-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    """Entry point."""
    args = build_arg_parser().parse_args(argv)
    counts = [int(tok) for tok in str(args.num_envs).split(",") if tok.strip()]
    return run_benchmark(num_envs=counts, json_out=args.json_out, csv_out=args.csv_out)


if __name__ == "__main__":
    main()
