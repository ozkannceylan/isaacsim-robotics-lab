# MuJoCo Port: Newton UR5e Labs

This lab ports the primitive UR5e cube-draw, table-force, and obstacle-slalom demos onto a local Newton 1.9 / MuJoCo Warp stack. The target machine is a Windows 11 laptop with an RTX 4050 Laptop GPU. The same controllers also run on a pure MuJoCo CPU backend, which is what the unit tests use when Newton is not installed.

## What it contains

- Self-contained primitive MJCF models in `models/`
- Analytical UR5e kinematics, Jacobian, and gravity compensation in `src/kinematics.py`
- Newton and MuJoCo backends in `src/runtime.py`
- Three demos: cube draw, 5 N table trace, obstacle slalom
- Optional headless `ViewerGL` capture in `src/capture.py`
- A throughput sweep in `src/benchmark.py`

## Run on the laptop

```bash
cd labs/mujoco_port
python src/demo_cube_draw.py --backend newton --device auto --num-envs 16 --steps 2200
python src/demo_force_table.py --backend newton --device auto --num-envs 1 --steps 26000
python src/demo_obstacle_slalom.py --backend newton --device auto --num-envs 1
python src/benchmark.py --num-envs 1,16,64,256
```

Recording is off unless `--record-dir` points at a directory outside the repository. Encode frames later with:

```bash
ffmpeg -y -framerate 30 -i frame_%05d.png -c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart out.mp4
```

## CPU verification

```bash
pytest labs/mujoco_port/tests/ -v
python labs/mujoco_port/src/demo_cube_draw.py --backend mujoco --device cpu --num-envs 1 --no-render
```

## Phase 2 Labs 1 and 2

See `docs/phase2_labs_1_2.md` for Lab 1 square draw, Lab 2 Menagerie UR5e cube draw, benchmark, and WGL-safe MP4 replay. CUDA commands use `--device cuda` and fail loudly if Warp CUDA is missing.

## Phase 3 Labs 3 and 4

See `docs/phase3_labs_3_4.md` for Lab 3 UR5e + Robotiq 5 N hybrid force control and Lab 4 RRT* 4-box slalom. CUDA commands use `--device cuda` and fail loudly if Warp CUDA is missing.

## Phase 4 Labs 5 and 6

See `docs/phase4_labs_5_6.md` for Lab 5 UR5e + Robotiq pick-and-place and Lab 6 dual UR5e coordinated approach and cooperative carry. CUDA commands use `--device cuda` and fail loudly if Warp CUDA is missing.

## Docs

- English: `docs/overview.md`, `docs/phase2_labs_1_2.md`, `docs/phase3_labs_3_4.md`, `docs/phase4_labs_5_6.md`
- Turkish: `docs-turkish/genel-bakis.md`, `docs-turkish/faz2_lab_1_2.md`, `docs-turkish/faz3_lab_3_4.md`, `docs-turkish/faz4_lab_5_6.md`
