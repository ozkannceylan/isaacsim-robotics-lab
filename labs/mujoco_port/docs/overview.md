# MuJoCo Port Overview

## Purpose

`labs/mujoco_port` rebuilds three MuJoCo UR5e exercises on Newton 1.9 with a MuJoCo CPU fallback. The models are primitive geometry only. No Pinocchio, no mesh downloads, and no cloud GPU are required for the CPU tests.

## Models

| File | Role |
| --- | --- |
| `models/ur5e.xml` | Six-joint primitive UR5e, `dt=0.002`, no floor |
| `models/ur5e_probe.xml` | Same chain plus a 10 mm probe, `dt=0.001` |
| `models/scene_table.xml` | Probe robot and a table whose top surface is `z=0.17 m` |
| `models/scene_obstacles.xml` | Robot, table at `z=0.315 m`, four staggered boxes |

Robot files omit the floor plane. Newton adds one global ground after world replication. Scene files keep a single plane so `mujoco.MjModel.from_xml_path` still loads them. `runtime.resolve_mjcf_with_includes` inlines `<include>` tags before `ModelBuilder.add_mjcf`, including the robot `<default>` block and the intra-arm `<contact><exclude>` pairs. Those excludes remove capsule self-contacts at the joints. Probe-table and arm-obstacle contacts stay enabled. The table scene timestep is read from the MJCF `<option>` (`0.001 s`). A Newton import may report `nsensor=0`; the force demo reads probe/table contact force and does not depend on the MJCF force sensor.

## Controllers

- Cube draw solves one closed joint trajectory for a 0.18 m cube and indexes each environment by a phase offset. The walk retraces three edges and returns to the start vertex.
- Force table approaches the table, then runs hybrid control: XY impedance, orientation hold, and a PI loop that regulates 5 N of contact force. The Y sweep lasts 20 s so the raw contact force stays in band. The gate uses the raw force, not the filtered trace.
- Obstacle slalom solves collision-free IK for an axis-aligned weave, connects blocked joint-space edges with RRT, and tracks the path with PD plus gravity compensation.

## Backends

`make_backend(..., backend="newton")` builds `SolverMuJoCo`. `backend="mujoco"` uses native `mujoco.mj_step`. `backend="auto"` selects Newton when the package imports. An explicit `--backend newton` or `--device cuda` request raises if that runtime is unavailable. Newton's CPU MuJoCo solver is single-world, so `device="cpu"` with `num_envs > 1` raises for an explicit Newton request and uses the MuJoCo CPU backend when the backend is `auto`. Newton geom and body labels are matched by exact name or by the `name_<index>` suffix Newton adds. Contact reads sync each world with `mujoco_warp.get_data_into` before measuring. The solver keeps the MJCF integrator (`RK4`). On the CPU backend, `implicitfast` also kept cube RMSE under 10 mm and the raw 5 N band above 85%. The models stay on `RK4` until Newton step time is remeasured on the laptop.

Headless capture uses `newton.viewer.ViewerGL(headless=True)` only when `--record-dir` is set. Frames stay outside the repository.

## Verification gates

- FK error `< 1e-4 m`, Jacobian error `< 1e-3`, gravity torque error `< 0.1 Nm`
- Cube RMSE `< 10 mm`
- Force trace in-band (`5 ± 1 N`) for at least 85% of the steady sweep, XY error `< 10 mm`
- Slalom obstacle contacts `0`, joint tracking RMS `< 0.05 rad`
