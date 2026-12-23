# MuJoCo Port Plan

## Goal

Port the primitive UR5e cube, force-table, and obstacle-slalom labs onto a local Newton 1.9 runtime, with a MuJoCo CPU backend for machines that do not have Newton installed.

## Scope

- Self-contained MJCF models under `models/`
- Analytical kinematics with no Pinocchio dependency
- Three demo controllers and a throughput benchmark
- Pytest coverage for kinematics, model loading, and demo gates
- English and Turkish overview docs

## Out of scope

- Isaac Sim RTX rendering
- Cloud GPU instances
- Mesh assets from external model zoos
- Committing recorded MP4 or PNG sequences

## Verification

Run `pytest labs/mujoco_port/tests/ -v` on the MuJoCo CPU backend. Newton `SolverMuJoCo` and `ViewerGL` still need a live pass on the laptop runtime.
