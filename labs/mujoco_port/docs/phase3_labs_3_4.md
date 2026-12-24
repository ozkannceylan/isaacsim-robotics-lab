# Phase 3: Labs 3 and 4 on Kit-less Newton

This note ports `mujoco-robotics-lab` Labs 3 and 4 at `bccdbd146f527fa58d1519001f0df5197b3d49fa` onto the Phase 2 Newton / MuJoCo CPU stack. Pinocchio, coal, and TOPP-RA are replaced by MuJoCo 4.1.0 analytical FK / Jacobian / gravity, MuJoCo geometry collision checks, and the Lab 4 quintic timing fallback.

The pinned Lab 3 source is hybrid 5 N table-contact force control plus a constant-force line-trace capstone. Lab 4 is an RRT* slalom through four staggered tabletop boxes.

## Specs copied from the source labs

Lab 3 uses Menagerie UR5e + Robotiq 2F-85 attached at `attachment_site` with prefix `2f85_`. Timestep is `0.001`. The table sits at `[0.45, 0.0, 0.30]` with half-size `[0.30, 0.40, 0.015]`, so the surface is `z=0.315`. The pinch site starts at `DEFAULT_APPROACH_HEIGHT = 0.315 + 0.1558 + 0.12 = 0.5908`. Approach descends at `0.05 m/s` with Cartesian impedance `Kp=800`, `Kd=80`. Contact is detected when the EMA-filtered EE-table force (`alpha=0.2`) exceeds `0.5 N`. Hybrid control then regulates `F_desired=5 N` with `K_fp=5`, `K_fi=10`, and Z damping `K_dz=30`. Hold uses `Kp=500`, `Kd=50`. The line trace runs `[0.40, 0] -> [0.45, 0]` after `1.5 s` settle, `6 s` quintic trace, and `1 s` hold, with `Kp=2000`, `Kd=100`.

Lab 3 gates:

- Hold: mean force within `1 N` of `5 N`, `>90%` of settled samples in `5±1 N`, max XY error `<5 mm`
- Line trace: `>90%` of trace samples in `5±1 N`, max XY tracking error `<5 mm`

Lab 4 uses the same arm and table plus four boxes:

| Box | Position | Half-size |
| --- | --- | --- |
| box_1 | `[0.40, -0.15, 0.415]` | `[0.05, 0.05, 0.10]` |
| box_2 | `[0.50, 0.15, 0.415]` | `[0.05, 0.05, 0.10]` |
| box_3 | `[0.60, -0.15, 0.415]` | `[0.05, 0.05, 0.10]` |
| box_4 | `[0.70, 0.15, 0.415]` | `[0.05, 0.05, 0.10]` |

Nine Cartesian waypoints at `z=0.56` run from start `[0.32, -0.30]` to exit `[0.76, 0.00]`. RRT* uses step `0.16`, goal bias `0.20`, rewire radius `0.90`, goal tolerance `0.10`, `max_iter=2000`, and seeds `(42, 17, 7, 100, 200, 333, 500)`. Shortcutting uses `220` iterations. Minimum box clearance is `0.03 m`. Velocity and acceleration limits are scaled by `0.18` and `0.14`. Execution is joint PD + gravity with `Kp=400`, `Kd=40`.

Lab 4 gates: RMS tracking `<0.05 rad`, final joint error `<0.10 rad`, min clearance `>=0.03 m`, goal EE error `<0.02 m`, zero obstacle contacts, `overflow_count==0`.

## Force, collision, and Newton loading

Contact force is the Lab 3 sum of EE-table `mj_contactForce` normals, taking `wrist_3_link` and every `2f85_` body. Menagerie position servos are inverted with live `actuator_length` and `actuator_velocity`, matching the source `apply_arm_torques` path. Using current `qpos` / `qvel` after `mj_step` is a different sample: those actuator fields still hold the previous transmission state.

Collision truth is the executed MuJoCo geometry. Planning checks robot-obstacle, robot-table, and non-adjacent self pairs, skipping intra-gripper `2f85_` pairs. CUDA contact counts come from `mjw_data.nacon`. Actuator forces on the Warp path come from `mjw_data.qfrc_actuator.numpy()`.

Newton loads the cached scene with `builder.add_mjcf(str(bundle.xml_path), ...)`. Collider filters are the collected class names `('2f85_collision', '2f85_pad_box1', '2f85_pad_box2', 'collision', 'eef_collision')`. Visual classes are `('2f85_visual', 'visual')`. Table, floor, and box geoms have no MJCF class, so ViewerGL replay sets `ShapeFlags.VISIBLE`. Overlay origins use `state.body_q + viewer.world_offsets`. Line buffers use `device=viewer.device`. `--device cuda` raises if Warp CUDA is missing.

Newton converts the Robotiq closed loops into extra ball coordinates (`joint_q` length 22 versus MuJoCo `nq=14`). Lab 3/4 therefore read MuJoCo-ordered state, and reset writes the MuJoCo 14-vector into the Newton hinge prefix.

## CUDA contact ids and host sync

`skip_visual_only_geoms=True` compiles a compact solver model. On the Lab 3 table scene the bundle model has `ngeom=63` with `table_top=58` and `2f85_right_pad1=42`, while `solver.mj_model` and `mjw_model` have `ngeom=29` with `table_top=24` and `2f85_right_pad1=16`. Warp `mjw_data.contact.geom` uses those compact solver ids. Lab 3 therefore resolves `ee_ids` and `table_gid` on `sim.solver.mj_model` (or `sim.model` on the CPU backend). Bundle ids are never compared with solver contacts. Newton body labels are prefixed, so EE matching accepts `wrist_3_link` and `2f85_` inside those labels. `read_contact_force_z` raises if `table_gid` or a contact geom id is outside that model's `ngeom`, or if `geom_bodyid` is outside `nbody`. CUDA force reads use `mjw_data.contact.geom` because `get_data_into` can leave host `geom1`/`geom2` corrupted.

`NewtonFileSim` keeps a per-step `_step_seq`, incremented on `reset()`, `solver_step()`, and after a graphed launch. The synced `(mj_model, mj_data, contact_geoms)` snapshot is cached for that sequence, so `get_data_into` runs at most once per step. CUDA `get_qpos()` / `get_qvel()` read `mjw_data.qpos` / `qvel` with shape `(nworld, nq)` or `(nq,)`. CUDA torque inversion reads `mjw_data.actuator_length` / `actuator_velocity` the same way. `sync_sim_world` checks freshness against `mjw_data.qpos`, not a second host copy. When `live_ncon(sim)==0`, Lab 3 returns `0.0` force and Lab 4 returns no obstacle contacts without calling `get_data_into`. The RTX 4050 probe recorded `ncon_gpu == mj_data.ncon == 1` at first table touch, so a zero `nacon` is treated as free space.

Lab 3 and Lab 4 JSON payloads now include `get_data_into_calls`, `wall_s`, `ms_per_step`, and `ncon_max`. After this change a free-space CUDA step should report `0` syncs, and a contact step should report at most `1`.

`--graphed 1` still captures Lab 2's ping-pong CUDA graphs. Each graphed launch calls `note_solver_step()` so the cache cannot serve a previous step. This VM has no CUDA driver, so SolverMuJoCo + Robotiq closed-loop graph capture was not executed here. If capture raises on the laptop, run `--graphed 0`; the ungraphed path remains the correctness path.

## Fast-move CPU / Newton difference

An RTX 4050 probe started Lab 3 near the table at pinch `z=0.4738`. The approach target starts at `DEFAULT_APPROACH_HEIGHT=0.5908`, so the arm moves quickly upward with no contact. That probe reported max EE difference `52.26 mm`, final `2.49 mm`, and max arm joint difference `0.0597 rad`.

The same 2000-step open-loop approach was rerun on this VM with native MuJoCo CPU versus `newton-cpu`. No table contact occurred. Results: max EE `52.21 mm`, final `2.54 mm`, max arm `q` `0.0596 rad`. The gap is therefore a Newton versus native `mj_step` difference, not a CUDA-only contact-id bug.

Reset does not explain it. After writing the MuJoCo 14-vector into the Newton hinge prefix, `joint_q[:14]` and host `qpos` match the requested pose to about `3e-8`. `newton-cpu` leaves `mjw_data.qpos` unused (`use_mujoco_cpu=True`); CUDA reads `mjw_data` only on the Warp solver.

`spec.attach` still warns: `impratio` parent `1` versus child `10`, keeping parent; `cone` parent `0` versus child `1`, keeping parent. Both the compiled bundle model and `solver.mj_model` keep `impratio=1` and pyramidal cone, so that warning is shared by CPU and Newton and is not by itself the 52 mm peak. Remaining candidates are Newton closed-loop conversion and SolverMuJoCo integration versus native MuJoCo. Physics gains, `F_desired`, and gate tolerances were left unchanged.

## Laptop commands (RTX 4050)

```bash
cd /path/to/isaacsim-robotics-lab
python labs/mujoco_port/tools/setup_menagerie.py
pytest labs/mujoco_port/tests/test_lab03_lab04.py -v --durations=10

python labs/mujoco_port/labs/lab_03_ur5e_force/run.py --device cuda --mode hold \
  --record /tmp/lab03_hold.npz --out-json /tmp/lab03_hold.json
python labs/mujoco_port/labs/lab_03_ur5e_force/run.py --device cuda --mode line \
  --record /tmp/lab03_line.npz --out-json /tmp/lab03_line.json
python labs/mujoco_port/labs/lab_03_ur5e_force/run.py --device cuda --mode line \
  --record /tmp/lab03_line.npz --render-mp4 /tmp/lab03_line.mp4 --out-json /tmp/lab03_line.json

python labs/mujoco_port/labs/lab_04_rrt_slalom/run.py --device cuda \
  --record /tmp/lab04.npz --out-json /tmp/lab04.json
python labs/mujoco_port/labs/lab_04_rrt_slalom/run.py --device cuda \
  --record /tmp/lab04.npz --render-mp4 /tmp/lab04.mp4 --out-json /tmp/lab04.json
```

`--render-mp4` starts a second process that reads the `.npz` and uses ViewerGL only. Do not import `mujoco.Renderer` in that process. `FFMPEG_BIN` and `FFMPEG_CODEC` override the encoder. Windows `.cmd` / `.bat` shims go through `cmd /c` via `shared/ffmpeg_encode.py` and `is_windows()`.

Newton 1.9 stores `body_world_start` as an exclusive end. On the Lab 3 table model, `body_q.shape == (22, 7)` and `body_world_start == [22, 22, 22]`. On the Lab 4 obstacle model, `body_q.shape == (26, 7)` and `body_world_start == [26, 26, 26]`. Indexing `body_q[starts[0]]` therefore raises `IndexError`. `shared/viewer_replay.py` uses `starts[0]` only when `0 <= starts[0] < body_q.shape[0]`, otherwise it falls back to body `0` (`ur5e/worldbody/base`) and still adds `viewer.world_offsets[0, :3]`. Replay visibility uses `shape_label`: `*_visual` meshes and unclassed table / floor / `box_` geoms get `ShapeFlags.VISIBLE`. Robot collision meshes stay hidden so they do not z-fight the visual links.

## VM CPU results

Measured on the Cloud Agent VM (`solver_mode=mujoco_cpu`, no CUDA driver):

| Run | Result |
| --- | --- |
| Lab 3 hold | mean `4.888 N`, in-band `99.96%`, max XY `3.61 mm`, passed |
| Lab 3 line | mean `5.002 N`, in-band `94.32%`, max XY `1.69 mm`, contact `4.823 s`, passed |
| Lab 4 slalom | RMS `0.00058 rad`, final `0.00015 rad`, min clearance `0.03045 m`, goal `0.00014 m`, obstacle contacts `0`, planning `92.3 s`, duration `67.35 s`, passed |

The original Lab 3 line trace on this VM also reports contact `4.823 s` and in-band `94.32%`. CUDA gates were not run on this VM: `--device cuda` raised `CUDA device requested but warp.is_cuda_available() is false`. The `@pytest.mark.cuda` Lab 3/4 check is skipped automatically here.

## RTX 4050 CUDA results

Measured on the laptop RTX 4050 after `a7971397aa4192352218694eb7a02144b44e5ba0`:

| Run | Result |
| --- | --- |
| Targeted pytest | `16 passed`, `1 skipped` (`test_cuda_request_fails_without_fallback`), `0 failed`, `98.34 s`; `test_cuda_lab3_contact_and_lab4_step_cost` `22.22 s` |
| Lab 3 replay probe | `cuda_g0` `61.01 ms/step`, `cuda_g1` `29.33 ms/step`, `g0_vs_g1` `0.0 / 0.0`; `get_data_into` `0` when `ncon=0`, max `1` when `ncon>0` |
| Lab 4 free-space probe | `cuda_g0` `37.46 ms/step`, `cuda_g1` `4.98 ms/step`, `get_data_into=0` |
| Lab 3 hold CUDA `--graphed 1` | passed, `wall_s=152.37` (`19.05 ms/step`), mean `4.912 N`, in-band `100.0%`, max XY `2.97 mm`, overflow `0`, `ncon_max=2`, `get_data_into_calls=3180` |
| Lab 3 line CUDA `--graphed 1` | passed, `wall_s=302.53` (`22.81 ms/step`), mean `5.004 N`, in-band `99.78%`, max XY `1.60 mm`, overflow `0`, `ncon_max=4`, `get_data_into_calls=7758` |
| Lab 4 slalom CUDA `--graphed 1` | passed, planning `561.73 s`, `wall_s=654.23` (about `92.5 s` for `67850` CUDA steps), duration `67.35 s`, RMS `0.001565 rad`, final `3.33e-5 rad`, goal `0.000100 m`, min clearance `0.03066 m`, obstacle contacts `0`, `ncon_max=0`, overflow `0`, `get_data_into_calls=0` |

The first RTX 4050 MP4 attempt crashed in `rendered_origin()` with `IndexError` because `body_world_start[0]` equalled `body_count`. After the exclusive-end fallback, diagnostic renders wrote `lab03_hold.mp4` (`243` frames), `lab03_line.mp4` (`402` frames), and `lab04_slalom.mp4` (`2057` frames).
