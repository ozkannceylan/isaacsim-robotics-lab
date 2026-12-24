# Phase 4: Labs 5 and 6 on Kit-less Newton

This note ports `mujoco-robotics-lab` Labs 5 and 6 at `bccdbd146f527fa58d1519001f0df5197b3d49fa` onto the Phase 3 Newton / MuJoCo CPU stack. Pinocchio, coal, and TOPP-RA stay out of the Windows path. Analytical FK, Jacobian, gravity, collision checks, and quintic timing come from MuJoCo 4.1.0 and the Lab 4 planner helpers.

## Specs copied from the source labs

Lab 5 keeps the source table and cube. The table sits at `[0.45, 0.0, 0.300]` with half-size `[0.35, 0.45, 0.015]`, so the surface is `z=0.315`. The grasp cube is a 40 mm box, mass `0.15`, friction `1.5`, `condim=4`, at Box A `[0.35, 0.20, 0.335]`. Place target Box B is `[0.35, -0.20, 0.335]`. Pregrasp clearance is `0.15 m`. Joint impedance uses `Kp=400`, `Kd=40`. Cartesian impedance uses `Kp=600`, `Kd=60` plus rotational `20 / 2`. Transport timing is scaled by `0.22 / 0.15`. The place gate is `30 mm` lateral error.

Lab 6 keeps the source dual-arm layout. Left base is the origin, right base is `[1, 0, 0]`, and both bases keep the Menagerie orientation. The table sits at `[0.5, 0.0, 0.15]` with half-size `[0.20, 0.30, 0.02]`, surface `z=0.17`. The carry box half-size is `[0.15, 0.075, 0.075]`, density `296`, friction `2.0`, at `[0.5, 0.0, 0.245]`. EE sites use `pos=0 0.1 0` and `quat=0.7071 -0.7071 0 0`. M1 gains are `Kp=100`, `Kd=10`. M3 gains are `Kp=500`, `Kd=50`. M4/M5 gains are `Kp=300`, `Kd=40`. Carry is `+Y` by `0.20 m`. Lift is `0.15 m`. CLOSE standoff is `-0.02 m`.

Lab 6 gates:

- M0: 12 hinge joints, 12 actuators, both EE z-axes point down (`dot > 0.9`)
- M1: steady-state joint error `< 0.001 rad`, velocity `< 0.01 rad/s`
- M2: FK error `< 1 mm`, IK round-trip `< 0.5 mm`
- M3: EE error `< 5 mm`, arrival difference `< 50 ms`, EE z-dot toward the box `> 0.9`
- M4/M5: lift `>= 13 cm`, carry `>= 18 cm` in `+Y`, place `dz < 3 cm`, rotation `< 10 deg`

## Adaptations

Lab 5 replaces the source custom parallel-jaw gripper with Menagerie Robotiq 2F-85 attached at `attachment_site` with prefix `2f85_`. IK targets the `2f85_pinch` site at the cube centre. Gripper open is `ctrl=0`, closed is `ctrl=200`. `spec.attach` keeps the UR5e parent contact options (`impratio=1`, pyramidal cone). Lab 5 writes the Robotiq child values onto the parent before attach: elliptic cone and `impratio=10`. Pad friction is raised to `1.5` and `condim=4` to match the source pads. CPU friction lift succeeded with those settings.

Lab 6 keeps the source weld-based carry and does not mount Robotiq grippers. Two Menagerie UR5e specs are attached with prefixes `left_` and `right_`. Parent integrator is `implicitfast` so the Menagerie child integrator is kept. Menagerie position servos are inverted from live `actuator_length` / `actuator_velocity` for all 12 actuators. Weld `eq_data` is written from the current relative pose before activation.

Newton body labels are prefixed (`ur5e/worldbody/.../wrist_3_link`, and `left_` / `right_` on the dual-arm scene). Lookups match the prefix plus leaf token. Compact `solver.mj_model` ids are used for contact reads. Warp `mjw_data.contact.geom` is the CUDA contact pair source. `qpos`, `qvel`, `actuator_length`, and `actuator_velocity` are read from `mjw_data`. Host `get_data_into` is cached once per step and skipped when `ncon == 0`.

ViewerGL replay reuses `shared/viewer_replay.py`. `grasp_box`, `box_geom`, `target_geom`, and Lab 6 `box` / `box_geom` are treated as visible scene shapes. `log_lines` still passes `device=viewer.device`.

`NewtonFileSim.reset` now converts free-joint quaternions and angular velocities through `shared/floating_base.py`. Labs 3-4 have no free joint, so that conversion is the identity.

Lab 6 Newton / SolverMuJoCo `qpos` order is left arm, box free joint, then right arm. The bundle order is left arm, right arm, then box. Reset and `get_qpos` / `get_qvel` remap by joint name. Solver weld names are empty, so `left_grasp` / `right_grasp` resolve by the wrist-box body pair.

Newton compiles SolverMuJoCo at `0.002 s` unless the runtime writes the MJCF timestep back. Lab 5 and Lab 6 keep `dt=0.001`. `NewtonFileSim` now takes that value from the bundle model.

## CPU gate numbers from this port

Lab 5 grasp-lift: contact during close `True`, lift box z `0.482 m`, `ncon_max=20`.
Lab 5 full cycle: box final `[0.350, -0.200, 0.335]`, lateral error `0.59 mm` (gate `30 mm`).
Lab 6 M1: max joint error `0.000284 rad`, max velocity `0.00194 rad/s`.
Lab 6 M2: FK error `0.000 mm`, IK round-trip `0.078 mm`.
Lab 6 M3: EE error `0.098 / 0.061 mm`, arrival difference `3 / 1 ms`, z-dot `1.000 / 1.000`.
Lab 6 M4: lift `14.1 cm`, carry `21.7 cm` in `+Y`, place `dz 0.028 cm`, rotation `0.97 deg`.

`run.py --stage all` runs M0 through M5. M5 is the source capstone of the same cooperative carry as M4, so both stages call `run_m4` and report the same carry metrics, including the same `duration_s`.

## CUDA verification on RTX 4050

Live RTX 4050 runs confirmed Lab 5 CUDA. `lab05_cycle_cuda_g1.json` passed with lateral error `0.5918 mm`, `lift_box_z=0.4816 m`, `contact_during_close=true`, `transport_ok=true`, `overflow_count=0`, `ncon_max=20`, `get_data_into_calls=9238`, `n_steps=38034`, `wall_s=984.53`, `ms_per_step=25.89`. `lab05_grasp_cuda_g1.json` passed with `get_data_into_calls=2000`, `n_steps=15528`, `wall_s=301.66`, `ms_per_step=19.43`. `lab05_pick_place.mp4` placed the orange box on the green pad.

Newton 1.9 `SolverMuJoCo` appends `_<orig_geom_index>` to compact solver geom names, for example `ur5e/worldbody/grasp_box/box_geom_64`. Geom, body, and equality lookups match the leaf token with an optional `_\d+` suffix. Newton CPU body labels flatten the same path with underscores, for example `MuJoCo Model_worldbody_box`. Lab 5 contact checks already use the substring `box_geom`, so those suffixed names still match.

Lab 6 CUDA M0-M3 passed. M4 and M5 failed on the first RTX 4050 run because `set_weld_relpose` and `set_weld_active` wrote only host `mj_model.eq_data` and `mj_data.eq_active`. Warp kept `eq_active` false and stale `eq_data`. The next `get_data_into` also copied the stale device `eq_active` back onto the host. The box lifted, then slipped when the `+Y` carry started.

On CUDA the same functions now copy the solver weld row into `solver.mjw_model.eq_data` and the solver weld flag into `solver.mjw_data.eq_active`. The copy uses the solver weld id, because the compact solver can have `neq=3` while the bundle has `neq=2`. The write is an in-place `assign` into the existing Warp arrays, so captured CUDA graphs keep the same device pointers. MuJoCo Warp constraint kernels read those arrays on every launch, so a weld toggle does not recapture the graph unless the device pointer changes. Activate and release both sync. Warp equality updates do not add extra `get_data_into` calls beyond the existing per-step host snapshot.

Newton CPU on this VM also exposes `mjw_model.eq_data` with shape `(1, 3)` and dtype `vec12`, plus `mjw_data.eq_active` with shape `(1, 3)` and dtype `bool`. The same in-place sync updates those arrays here. This VM has no Warp CUDA, so the `@pytest.mark.cuda` tests skip. Re-run Lab 6 `--device cuda --graphed 1` on the RTX 4050 after this follow-up and confirm M4/M5 carry gates.
