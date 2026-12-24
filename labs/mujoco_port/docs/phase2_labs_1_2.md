# Phase 2: Labs 1 and 2 on Kit-less Newton

This note covers the two-link square draw and the Menagerie UR5e cube draw. CPU numbers below were measured on the Cloud Agent VM. CUDA gates stay unrun until the laptop RTX 4050 run.

## Evidence rules

- `--device cuda` raises if Warp CUDA is missing. There is no silent CPU fallback.
- Metrics JSON records `solver_mode`, `overflow_count`, and the device name.
- CUDA contact counts in the new tests come from `mjw_data.ncon` / `nacon` after `mujoco_warp.get_data_into` and a host `qpos` vs `joint_q` check. They do not treat unsynced `solver.mj_data.ncon` as fresh.
- CTRL_DIRECT is checked by a nonzero `ctrl` changing `qpos`. A boolean flag or `ctrl_source` alone is not treated as proof.
- `benchmark.py` times the same work for ungraphed and graphed steps: `write_ctrl` + solver step or `capture_launch` + state swap + overflow refresh. Graph mode captures both ping-pong directions, because a CUDA graph keeps the buffer addresses from capture time. PR #10 probe timings mixed `sim.step(ctrl)` with `solver.step(...)` alone, so this note does not quote a speedup ratio from that probe.
- `gap=0.1` and Menagerie class-name collection are reported only from commands run on this VM. CUDA `gap=0.1` was not run.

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

Newton 1.9 `ViewerGL.set_camera(pos, pitch, yaw)` takes pitch and yaw in degrees. Lab 1 looks at `[0.15, 0.15, 0.0]` from offset `[0.55, -0.85, 0.70]` and draws the square wire. The two-link capsules have no MJCF class, so Newton loads them as hidden colliders; the replay sets `ShapeFlags.VISIBLE` before capture. Lab 2 N=1 looks at `[0.15, 0.10, 0.40]` from offset `[0.80, -1.00, 0.55]` (about 1.46 m). Lab 2 N>1 reads each base from `state.body_q` and adds ViewerGL `world_offsets`, because `replicate` already matches the `1.4 m` grid and the viewer then shifts worlds again for display. Cube wires and the N=16 camera use those rendered origins. `FFMPEG_BIN` and `FFMPEG_CODEC` override the encoder (`libx264` by default; Windows `.cmd`/`.bat` shims go through `cmd /c`).

## VM CPU results

Measured on the Cloud Agent VM (`solver_mode=mujoco_cpu`, no CUDA driver):

| Run | RMS | Peak torque | ncon | overflow |
| --- | --- | --- | --- | --- |
| Lab 1 square | 0.009 mm | 0.072 Nm | n/a | 0 |
| Lab 2 N=1 cube | 0.262 mm | 19.33 Nm | 0 | 0 |

`pytest labs/mujoco_port/tests/test_lab01_lab02.py -v --durations=10`: **17 passed, 4 skipped**, 7.84 s. Slowest calls: two-link Newton CTRL_DIRECT 2.21 s, UR5e Newton CTRL_DIRECT 1.42 s, Lab 2 CPU N=1 1.19 s. The four skips are the CUDA gates, each with reason `CUDA Warp is unavailable`. Lab 2 now uses the closed 16-segment cube walk, so the CPU N=1 run is 8001 steps. `NewtonBatchSim.actuator_force` copies `mjw_data.qfrc_actuator` once when that field exists.

CPU diagnostic log from this VM (`build_ur5e_scene` + home pose):

- collected classes: `visual=('visual',)`, `collider=('collision', 'eef_collision')`
- MuJoCo CPU `ncon` at `Q_HOME`: `geom_gap=0` -> `0`; `geom_gap=0.1` -> `2`
- Newton CPU `ncon` at `Q_HOME`: `geom_gap=0` -> `0`; after writing `mj_model.geom_gap=0.1` and reset -> `1`
- Newton CPU UR5e `ctrl_source=[1, 1, 1, 1, 1, 1]`; 20 steps with `ctrl[0] += 0.25` moved `qpos` by `0.042281` rad

CUDA `ncon`, CUDA `gap=0.1`, graphed step time, and per-PID VRAM were not run. `--device cuda` raised `CUDA device requested but warp.is_cuda_available() is false`.

## Gates

| Lab | Gate |
| --- | --- |
| Lab 1 | RMS `< 0.1 mm`, `overflow_count == 0` |
| Lab 2 N=1 | RMS `< 0.5 mm`, peak torque `< 25 Nm`, `ncon == 0`, `overflow_count == 0` |
| Lab 2 N=16 | RMS `< 2.0 mm`, peak torque `< 25 Nm`, `overflow_count == 0` |
