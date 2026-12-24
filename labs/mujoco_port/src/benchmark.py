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

from kinematics import Q_HOME, pd_gravity_torque
from runtime import (
    DEFAULT_SPACING,
    MODELS_DIR,
    build_newton_scene,
    newton_available,
    parse_mjcf_option,
    resolve_device,
    resolve_mjcf_with_includes,
)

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


def vram_used_mb() -> float:
    """Return process-visible CUDA memory in MiB from Warp or ``nvidia-smi``."""
    try:
        import warp as wp

        getter = getattr(wp, "get_mem_info", None)
        if callable(getter):
            info = getter("cuda")
            if isinstance(info, (tuple, list)) and len(info) >= 2:
                free_b, total_b = float(info[0]), float(info[1])
                return max(total_b - free_b, 0.0) / (1024.0 * 1024.0)
        device = wp.get_device("cuda")
        total = getattr(device, "total_memory", None)
        free = getattr(device, "free_memory", None)
        if total is not None and free is not None:
            return max(float(total) - float(free), 0.0) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        )
        return float(out.decode("utf-8").strip().splitlines()[0])
    except Exception:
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


def _assign_home(state: Any, num_envs: int) -> None:
    """Write ``Q_HOME`` and zero velocity into a Newton state."""
    flat = np.repeat(Q_HOME.astype(np.float32), int(num_envs))
    state.joint_q.assign(flat)
    state.joint_qd.assign(np.zeros_like(flat))


BENCH_KP = np.array([700.0, 700.0, 600.0, 180.0, 180.0, 120.0], dtype=np.float64)
BENCH_KD = np.array([40.0, 40.0, 35.0, 10.0, 10.0, 8.0], dtype=np.float64)


def run_one(
    num_envs: int,
    device: str,
    warmup: int = 50,
    timed: int = 500,
    dt: float | None = None,
) -> dict[str, Any]:
    """Run one warmup+timed sweep entry that holds ``Q_HOME`` with PD torques."""
    sha = git_sha()
    row: dict[str, Any] = {
        "device": device,
        "solver_mode": "unavailable",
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
        return row
    if device == "cpu" and int(num_envs) > 1:
        row["status"] = "error:cpu_solver_single_world"
        row["solver_mode"] = "mujoco_cpu"
        return row
    try:
        xml_text = resolve_mjcf_with_includes(MODELS_DIR / "ur5e.xml")
        parsed_dt, _integrator = parse_mjcf_option(xml_text)
        step_dt = float(parsed_dt if dt is None else dt)
        model, solver = build_newton_scene(
            MODELS_DIR / "ur5e.xml",
            num_envs=num_envs,
            spacing=DEFAULT_SPACING,
            device=device,
            use_cpu_solver=(device == "cpu"),
            add_ground=True,
        )
        row["solver_mode"] = "mujoco_cpu" if bool(getattr(solver, "use_mujoco_cpu", False)) else "mujoco_warp"
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        _assign_home(state_0, num_envs)
        import newton

        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        vram_before = vram_used_mb() if device == "cuda" else 0.0

        def _step_once() -> None:
            """Hold Q_HOME with PD plus gravity compensation and advance one step."""
            field = getattr(control, "joint_f", None)
            if field is None:
                raise RuntimeError("Newton control.joint_f is missing")
            q = np.asarray(state_0.joint_q.numpy(), dtype=np.float64).reshape(num_envs, 6)
            qd = np.asarray(state_0.joint_qd.numpy(), dtype=np.float64).reshape(num_envs, 6)
            q_des = np.repeat(Q_HOME.reshape(1, 6), num_envs, axis=0)
            tau = pd_gravity_torque(q, qd, q_des, BENCH_KP, BENCH_KD).astype(np.float32).reshape(-1)
            field.assign(tau)
            solver.step(state_0, state_1, control, None, step_dt)

        for _ in range(warmup):
            _step_once()
            state_0, state_1 = state_1, state_0
        _synchronize(device)
        t0 = time.perf_counter()
        for _ in range(timed):
            _step_once()
            state_0, state_1 = state_1, state_0
        _synchronize(device)
        elapsed = time.perf_counter() - t0
        step_ms = 1000.0 * elapsed / max(timed, 1)
        sim_fps = timed / max(elapsed, 1e-9)
        vram_after = vram_used_mb() if device == "cuda" else 0.0
        row.update(
            {
                "sim_fps": float(sim_fps),
                "total_env_steps_per_sec": float(sim_fps * num_envs),
                "step_ms": float(step_ms),
                "realtime_factor": float((timed * step_dt) / max(elapsed, 1e-9)),
                "vram_peak_mb": float(max(vram_after, vram_before)),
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
        try:
            if resolve_device("cuda") == "cuda":
                devices = ["cuda", "cpu"]
        except RuntimeError:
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
