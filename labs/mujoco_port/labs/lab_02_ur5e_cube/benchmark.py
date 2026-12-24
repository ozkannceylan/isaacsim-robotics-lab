"""Lab 2 step-time and per-PID VRAM benchmark.

Ungraphed and graphed timers cover the same control/state boundary:
``write_ctrl`` + solver step + state swap + overflow refresh.
They do not include IK, trajectory planning, or ViewerGL.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[2]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from labs.lab_02_ur5e_cube.run import (  # noqa: E402
    Q_HOME,
    NewtonBatchSim,
    make_lab2_sim,
)
from shared.runtime import require_cuda  # noqa: E402
from shared.scenes import build_ur5e_scene, menagerie_available  # noqa: E402

TIMER_COVERS = (
    "write_ctrl + solver_step_or_capture_launch + state_swap + overflow_refresh"
)


def parse_nvidia_smi_compute_apps(text: str) -> dict[int, float]:
    """Parse ``nvidia-smi --query-compute-apps=pid,used_memory`` CSV."""
    usage: dict[int, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("pid"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            usage[int(parts[0])] = float(parts[1])
        except ValueError:
            continue
    return usage


def query_pid_vram_mb(pid: int | None = None) -> dict[str, Any]:
    """Return per-PID VRAM from NVML or nvidia-smi, plus total GPU memory."""
    pid = int(os.getpid() if pid is None else pid)
    result: dict[str, Any] = {
        "pid": pid,
        "pid_used_memory_mb": None,
        "gpu_used_memory_mb": None,
        "gpu_total_memory_mb": None,
        "source": None,
    }
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        result["gpu_used_memory_mb"] = float(mem.used) / (1024.0 * 1024.0)
        result["gpu_total_memory_mb"] = float(mem.total) / (1024.0 * 1024.0)
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if int(proc.pid) == pid:
                result["pid_used_memory_mb"] = float(proc.usedGpuMemory) / (1024.0 * 1024.0)
                break
        result["source"] = "nvml"
        return result
    except Exception:
        pass
    try:
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        parsed = parse_nvidia_smi_compute_apps(apps)
        result["pid_used_memory_mb"] = parsed.get(pid)
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        used, total = [float(x.strip()) for x in gpu.splitlines()[0].split(",")]
        result["gpu_used_memory_mb"] = used
        result["gpu_total_memory_mb"] = total
        result["source"] = "nvidia-smi"
    except Exception as exc:
        result["source"] = f"unavailable: {exc}"
    return result


def _one_step(sim: Any, ctrl: np.ndarray, graph: Any | None) -> None:
    """Execute the timed work boundary once.

    CUDA Newton backends always do ``write_ctrl`` + solver advance + state swap
    + overflow refresh. Graph capture replaces only the solver advance with
    ``capture_launch``. CPU backends keep ``sim.step(ctrl)``.
    """
    if hasattr(sim, "write_ctrl") and hasattr(sim, "solver_step"):
        sim.write_ctrl(ctrl)
        if graph is None:
            sim.solver_step()
            return
        import warp as wp

        phase = int(getattr(sim, "_graph_phase", 0))
        wp.capture_launch(graph[phase])
        sim.state_0, sim.state_1 = sim.state_1, sim.state_0
        sim._graph_phase = 1 - phase
        sim._refresh_overflow()
        return
    sim.step(ctrl)


def _capture_graph(sim: NewtonBatchSim) -> tuple[Any, Any]:
    """Capture both ping-pong directions so graph replay follows the state swap."""
    import warp as wp

    graphs = []
    for state_in, state_out in ((sim.state_0, sim.state_1), (sim.state_1, sim.state_0)):
        with wp.ScopedCapture() as capture:
            sim.solver.step(state_in, state_out, sim.control, sim.contacts, sim.dt)
        graphs.append(capture.graph)
    sim._graph_phase = 0
    return graphs[0], graphs[1]


def time_steps(sim: Any, ctrl: np.ndarray, n_steps: int, graph: Any | None) -> float:
    """Return mean milliseconds per step for the shared work boundary."""
    for _ in range(5):
        _one_step(sim, ctrl, graph)
    t0 = time.perf_counter()
    for _ in range(int(n_steps)):
        _one_step(sim, ctrl, graph)
    elapsed = time.perf_counter() - t0
    return 1000.0 * elapsed / max(int(n_steps), 1)


def run_benchmark(
    device: str = "cuda",
    steps: int = 50,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Benchmark N=1 and N=16, optionally graphed on CUDA."""
    if not menagerie_available():
        raise FileNotFoundError("Menagerie UR5e is missing; run tools/setup_menagerie.py")
    if device == "cuda":
        require_cuda()
    elif device != "cpu":
        raise ValueError("device must be cuda or cpu")
    bundle = build_ur5e_scene(torque_mode=False)
    vram_before = query_pid_vram_mb()
    results: dict[str, Any] = {
        "device_requested": device,
        "timer_covers": TIMER_COVERS,
        "note": (
            "Ungraphed and graphed timers cover the same work. "
            "Do not compare these numbers with PR #10 probe timings, which "
            "measured sim.step(ctrl) against solver.step alone."
        ),
        "cases": [],
    }
    for num_envs in (1, 16):
        if device == "cpu" and num_envs > 1:
            sim = make_lab2_sim(bundle, "cpu", num_envs)
        elif device == "cpu":
            sim = make_lab2_sim(bundle, "cpu", 1)
        else:
            sim = NewtonBatchSim(bundle, num_envs=num_envs, device="cuda")
        sim.reset(Q_HOME)
        ctrl = np.repeat(Q_HOME.reshape(1, -1), num_envs if not hasattr(sim, "num_envs") else sim.num_envs, axis=0)
        if not hasattr(sim, "num_envs"):
            ctrl = Q_HOME
        ungraphed_ms = time_steps(sim, ctrl if hasattr(sim, "num_envs") else Q_HOME, steps, None)
        graphed_ms = None
        capture_error = None
        if device == "cuda":
            try:
                graph = _capture_graph(sim)
                graphed_ms = time_steps(sim, ctrl, steps, graph)
            except Exception as exc:
                capture_error = str(exc)
        metrics = sim.metrics()
        dt = float(bundle.mj_model.opt.timestep)
        case = {
            "num_envs": int(num_envs),
            "solver_mode": metrics["solver_mode"],
            "overflow_count": int(metrics["overflow_count"]),
            "ungraphed_step_ms": ungraphed_ms,
            "graphed_step_ms": graphed_ms,
            "capture_error": capture_error,
            "ungraphed_rtf": (dt * 1000.0 / ungraphed_ms) if ungraphed_ms > 0 else None,
            "graphed_rtf": None if not graphed_ms else (dt * 1000.0 / graphed_ms),
            "timer_covers": TIMER_COVERS,
            "njmax": int(getattr(sim, "njmax", bundle.njmax)),
            "nconmax": int(getattr(sim, "nconmax", bundle.nconmax)),
        }
        results["cases"].append(case)
    vram_after = query_pid_vram_mb()
    before = vram_before.get("pid_used_memory_mb")
    after = vram_after.get("pid_used_memory_mb")
    results["vram"] = {
        "before": vram_before,
        "after": vram_after,
        "pid_delta_mb": None if before is None or after is None else float(after) - float(before),
    }
    results["device_name"] = "cuda" if device == "cuda" else "cpu"
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = run_benchmark(args.device, args.steps, args.out_json)
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
