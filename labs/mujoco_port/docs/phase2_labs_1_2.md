# Phase 2: Labs 1 and 2 on Kit-less Newton

This note covers the two-link square draw and the Menagerie UR5e cube draw. CPU numbers below were measured on the Cloud Agent VM. CUDA gates stay unrun until the laptop RTX 4050 run.

## Evidence rules

- `--device cuda` raises if Warp CUDA is missing. There is no silent CPU fallback.
- Metrics JSON records `solver_mode`, `overflow_count`, and the device name.
- CUDA contact counts in the new tests come from `mjw_data.ncon` / `nacon` after a host copy of `joint_q`. They do not treat `solver.mj_data.ncon` as fresh by itself.
- CTRL_DIRECT is checked by a nonzero `ctrl` changing `qpos`. A boolean flag or `ctrl_source` alone is not treated as proof.
- `benchmark.py` times the same work for ungraphed and graphed steps: `write_ctrl` + solver step or `capture_launch` + state swap + overflow refresh. PR #10 probe timings mixed `sim.step(ctrl)` with `solver.step(...)` alone, so this note does not quote a speedup ratio from that probe.

## Laptop commands (RTX 4050)

```bash
cd /path/to/isaacsim-robotics-lab
python labs/mujoco_port/tools/setup_menagerie.py
pytest labs/mujoco_port/tests/test_lab01_lab02.py -v --durations=10

python labs/mujoco_port/labs/lab_01_2link/run.py --device cuda \
  --record /tmp/lab01.npz --out-json /tmp/lab01.json
python labs/mujoco_port/labs/lab_01_2link/run.py --device cuda \
  --record /tmp/lab01.npz --render-mp4 /tmp/lab01.mp4 --out-json /tmp/lab01.json

python labs/mujoco_port/labs/lab_02_ur5e_cube/run.py --envs 1 --device cuda \
  --record /tmp/lab02_n1.npz --out-json /tmp/lab02_n1.json
python labs/mujoco_port/labs/lab_02_ur5e_cube/run.py --envs 1 --device cuda \
  --record /tmp/lab02_n1.npz --render-mp4 /tmp/lab02_n1.mp4 --out-json /tmp/lab02_n1.json

python labs/mujoco_port/labs/lab_02_ur5e_cube/run.py --envs 16 --device cuda --graphed 1 \
  --record /tmp/lab02_n16.npz --out-json /tmp/lab02_n16.json
python labs/mujoco_port/labs/lab_02_ur5e_cube/run.py --envs 16 --device cuda \
  --record /tmp/lab02_n16.npz --render-mp4 /tmp/lab02_n16.mp4 --out-json /tmp/lab02_n16.json
python labs/mujoco_port/labs/lab_02_ur5e_cube/benchmark.py --device cuda \
  --out-json /tmp/lab02_bench.json
```

`--render-mp4` starts a second process that reads the `.npz` and uses ViewerGL only. Do not import `mujoco.Renderer` in that process.

## VM CPU results

Measured on the Cloud Agent VM (`solver_mode=mujoco_cpu`, no CUDA driver):

| Run | RMS | Peak torque | ncon | overflow |
| --- | --- | --- | --- | --- |
| Lab 1 square | 0.009 mm | 0.072 Nm | n/a | 0 |
| Lab 2 N=1 cube | 0.292 mm | 19.26 Nm | 0 | 0 |

`pytest labs/mujoco_port/tests/test_lab01_lab02.py -v`: 9 passed, 4 skipped. The skips are the four CUDA gates, each with reason `CUDA Warp is unavailable`. `--device cuda` raised `CUDA device requested but warp.is_cuda_available() is false`.

## Gates

| Lab | Gate |
| --- | --- |
| Lab 1 | RMS `< 0.1 mm`, `overflow_count == 0` |
| Lab 2 N=1 | RMS `< 0.5 mm`, peak torque `< 25 Nm`, `ncon == 0`, `overflow_count == 0` |
| Lab 2 N=16 | RMS `< 2.0 mm`, peak torque `< 25 Nm`, `overflow_count == 0` |
