# MuJoCo Port Lessons

## L-001: Include tags and floor planes

- **Symptom:** Scene MJCFs use `<include>` and a floor plane.
- **Root cause:** Newton `add_mjcf` is unreliable with relative includes, and replicated worlds must not each own a giant plane.
- **Fix:** Inline includes in `runtime.py`. Keep robot files floor-free and add one ground on the Newton root builder.
- **Takeaway:** Resolve the XML before it reaches Newton.

## L-002: Force readings must come from contact, not a free-space sensor

- **Symptom:** The force controller entered contact mode in the air and never regulated 5 N.
- **Root cause:** A site force sensor reported a small nonzero value with `ncon=0`.
- **Fix:** Read `mj_contactForce` for the probe/table pair and treat missing contacts as 0 N.
- **Takeaway:** Contact mode should start from a measured contact.

## L-003: A reachable end-effector pose can still collide

- **Symptom:** Slalom IK reached the Cartesian via-points, but the forearm hit the boxes and the table.
- **Root cause:** Position IK ignores the rest of the arm. Straight Cartesian chords also cut the obstacle corners.
- **Fix:** Score whole-arm clearance, reject table/floor/self contacts, weave on axis-aligned segments, and connect blocked joint edges with RRT. The far north reach lifts to 0.58 m because the low branch cannot continue past `x=0.65 m`.
- **Takeaway:** Check every link, not only `tool_site`.

## L-004: Stop-and-go joint holds saturate the motors

- **Symptom:** Repeating each planned sample made tracking RMS exceed 0.05 rad.
- **Root cause:** The reference jumped, torque clipped at 180 Nm, and the arm lagged through tight clearances.
- **Fix:** Resample the joint path at a constant speed and track it with velocity feedforward.
- **Takeaway:** A collision-free geometric path still needs a feasible time law.

## L-005: Newton renames geoms and leaves GPU `mj_data` stale

- **Symptom:** Live Newton force read about 950 N with `ok=True`, and slalom reported zero obstacle contacts with infinite clearance.
- **Root cause:** Newton labels geoms like `probe_tip_13`, so exact lookup returned -1 and the force reader summed every contact. GPU `solver.mj_data` was not updated until `mujoco_warp.get_data_into`.
- **Fix:** Resolve names by exact match or unique `name_<index>` suffix, raise if missing, sync each world, and keep the signed probe force.
- **Takeaway:** A contact metric is valid only after the names resolve and the host copy matches `state.joint_q`.

## L-006: A sliding 5 N contact chatters when the sweep is fast

- **Symptom:** Filtered force stayed near 5 N, but the raw force left the ±1 N band on most of the Y sweep.
- **Root cause:** At the old 5 s sweep the probe separated for single steps even though the mean force was correct. A stationary 5 N hold did not chatter.
- **Fix:** Stretch the Y sweep to 20 s and regulate on the raw force.
- **Takeaway:** Gate the force demo on the raw contact sample.

## L-007: Primitive arm capsules generate self-contacts

- **Symptom:** Live Newton reported `nacon=30` for one UR5e and cube tracking sat near 180 Nm with about 110 ms per step.
- **Root cause:** Adjacent primitive capsules overlap at the joints. CPU MuJoCo already filters parent-child pairs, but the live Warp run still counted those overlaps.
- **Fix:** Add `<contact><exclude>` for every intra-arm body pair. Keep probe-table and arm-obstacle collisions enabled. CPU tests assert `ncon == 0` at `Q_HOME` and along the cube path.
- **Takeaway:** Disable only self-contacts. A scene-wide self-collision flag would also drop the contacts the demos measure.

## L-008: RK4 stays because the force gate was tuned on it

- **Symptom:** RK4 evaluates dynamics four times per step, and the live cube run was slow while self-contacts were active.
- **Root cause:** The MJCF integrator is `RK4`. Newton uses that value when the solver is given the parsed integrator string.
- **Fix:** Keep `RK4`. On the CPU backend, `implicitfast` also held cube RMSE at 5.30 mm and the raw force band at 97.6%. The shipped models stay on `RK4` until the laptop remeasures Newton step time after the self-contact excludes.
- **Takeaway:** Change the integrator only after both the cube RMSE and the raw force band still pass on the target solver.

## L-009: Lab 3 CUDA force reads must use compact solver geom ids

- **Symptom:** RTX 4050 Lab 3 CUDA never detected table contact. `read_contact_force_z` stayed `0.0` while `ncon=1-2` and `mj_contactForce` showed tens of newtons.
- **Root cause:** `skip_visual_only_geoms=True` makes `bundle.mj_model.ngeom=63` and `solver.mj_model.ngeom=29`. `table_top` is `58` on the bundle and `24` on the solver. Warp contacts use the compact ids. Host `geom1`/`geom2` after `get_data_into` can also be corrupted.
- **Fix:** Resolve EE bodies and `table_gid` on `solver.mj_model`, match Newton-prefixed body names, read Warp `contact.geom`, and raise if an id is outside that model.
- **Takeaway:** Contact ids belong to the model that produced the contact arrays.

## L-010: One `get_data_into` per CUDA step is enough

- **Symptom:** Lab 3 CUDA issued `8` full `get_data_into` copies per `1 ms` step, about `217 ms/step` on an RTX 4050.
- **Root cause:** `sync_sim_world`, `get_qpos()`, torque inversion, and force reads each copied the whole Warp state. `get_qpos()` itself called `_solver_mj()`.
- **Fix:** Cache one host snapshot per `_step_seq`. Read `qpos`, `qvel`, `actuator_length`, and `actuator_velocity` from `mjw_data`. Skip the copy when `nacon==0`.
- **Takeaway:** Device vectors are cheap. A full host sync is not.

## L-011: Newton 1.9 `body_world_start` is an exclusive end

- **Symptom:** Lab 3 and Lab 4 `--render-mp4` crashed with `IndexError: index 22 is out of bounds for axis 0 with size 22` (Lab 4: index `26` / size `26`).
- **Root cause:** Newton 1.9 stores `body_world_start == [body_count, body_count, body_count]` for one world. `rendered_origin()` treated `starts[0]` as a body index.
- **Fix:** Use `starts[0]` only when it is in range. Otherwise use body `0` (`ur5e/worldbody/base`) and still add `viewer.world_offsets[0, :3]`.
- **Takeaway:** Do not index `body_q` with an exclusive world end.

## L-012: Replay must not show robot collision meshes

- **Symptom:** Lab 3/4 MP4 frames showed bright debug-colored links and z-fighting on `upper_arm_link` and `wrist_2_link`.
- **Root cause:** `_show_scene_shapes()` set `ShapeFlags.VISIBLE` on every shape, including robot collision meshes that sit on the visual meshes.
- **Fix:** Use `shape_label` to show `*_visual` meshes and unclassed table / floor / `box_` geoms only. Leave robot collision shapes hidden.
- **Takeaway:** Unclassed scene geoms need visibility. Robot colliders do not.
