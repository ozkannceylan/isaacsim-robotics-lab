# MuJoCo Port Architecture

## Data flow

```
MJCF models
   │
   ├─ resolve_mjcf_with_includes
   │
   ├─ MujocoCpuBackend ── mj_step / mj_contactForce
   │
   └─ NewtonBackend ── ModelBuilder.add_mjcf ── SolverMuJoCo.step
                              │
                              └─ optional ViewerGL capture
```

## Modules

- `runtime.py` selects the device, inlines includes, builds either backend, and reads probe contact force through defensive attribute checks.
- `kinematics.py` implements FK, COM FK, the 6x6 Jacobian, DLS IK, and gravity torque from the MJCF chain.
- `demo_cube_draw.py`, `demo_force_table.py`, and `demo_obstacle_slalom.py` own the three controllers.
- `capture.py` converts ViewerGL frames, draws a PIL HUD, and writes PNG files.
- `benchmark.py` sweeps environment counts and writes JSON/CSV.

## Replication note

Robot MJCFs have no floor. The Newton builder adds one ground plane after `replicate`, so batched worlds do not stack overlapping planes.
