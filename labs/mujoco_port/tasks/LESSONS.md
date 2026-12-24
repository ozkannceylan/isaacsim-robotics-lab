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

## L-013: `spec.attach` drops Robotiq elliptic cone and impratio

- **Symptom:** Lab 5 attach warned `impratio: parent 1 vs child 10, cone: parent 0 vs child 1` and kept the parent values.
- **Root cause:** Menagerie UR5e defaults are a pyramidal cone and `impratio=1`. The 2F-85 child asks for an elliptic cone and `impratio=10`. Attach keeps the parent.
- **Fix:** Write elliptic cone and `impratio=10` on the parent spec before attach, then raise pad friction to `1.5` and `condim=4`. CPU friction lift held the 40 mm cube.
- **Takeaway:** Inspect compiled `opt.impratio` and `opt.cone` after every gripper attach. Do not assume the child contact options survived.

## L-014: Lab 5 IK seeds from Q_HOME can miss the B-side branch

- **Symptom:** A swing seed from pregrasp reached the Box B preplace pose, but unnamed arm collision geoms sat 36-40 mm inside `table_top`.
- **Root cause:** DLS IK is obstacle-blind. The first converged family put the upper arm through the table.
- **Fix:** Validate every Lab 5 IK solution with the same parked-cube collision checker that RRT* uses, and keep fallback seeds plus random restarts.
- **Takeaway:** A reachable pinch pose is not a planning goal until the whole arm is collision-free.

## L-015: Dual-arm weld carry needs the live relative pose

- **Symptom:** Source Lab 6 launched the box when welds were activated with compiled `eq_data`.
- **Root cause:** Weld constraints lock the relative pose stored at compile time, not the pose at grasp.
- **Fix:** Write current wrist-to-box relative position and quaternion into `eq_data` before setting `eq_active=1`. CPU M4 lifted `14.1 cm` and carried `21.7 cm` in `+Y`.
- **Takeaway:** Never activate a runtime weld with the compile-time relative pose.

## L-016: Free-joint reset must convert MuJoCo and Newton quaternions

- **Symptom:** Lab 5 and Lab 6 scenes add a cube or box free joint. Writing MuJoCo `qpos` straight into Newton `joint_q` would swap quaternion order.
- **Root cause:** MuJoCo stores free-joint quaternions as `wxyz`. Newton stores `xyzw`.
- **Fix:** `NewtonFileSim.reset` converts through `shared/floating_base.py`. Labs 3-4 have no free joint, so the conversion is the identity.
- **Takeaway:** Any Newton reset that writes a free body must convert quaternion order and angular-velocity frame.

## L-017: Dual-arm Newton qpos order is left, box, then right

- **Symptom:** Lab 6 Newton reset left the box at `x=0` and folded the right wrist into the floor.
- **Root cause:** The bundle model stores `qpos` as left arm, right arm, then box. SolverMuJoCo stores left arm, box free joint, then right arm. Writing the bundle vector into `joint_q[:nq]` mixed those blocks. Solver equality names are also empty, so `left_grasp` lookup failed.
- **Fix:** Map joints by name on reset, `get_qpos`, and `get_qvel`. Resolve unnamed solver welds by the wrist-box body pair.
- **Takeaway:** Never assume Newton or solver coordinate order matches the compiled bundle, especially with two arms and a free body.

## L-018: NewtonFileSim must keep the MJCF timestep

- **Symptom:** Lab 6 Newton CPU M1 missed the `0.001 rad` gate. Wrist joints froze on every other step when the servo inversion used `actuator_velocity`.
- **Root cause:** SolverMuJoCo compiles at the Newton default `0.002 s`. `NewtonFileSim` copied that solver timestep instead of the bundle `0.001 s`. At `0.002 s`, the lagged `actuator_velocity` sample made the dual-arm step alternate between motion and a frozen state.
- **Fix:** Take `dt` from `bundle.mj_model.opt.timestep` and write it onto the solver model, matching the Lab 1/2 runtime.
- **Takeaway:** Never trust the compiled Newton solver timestep. Align it to the MJCF before the first reset.

## L-019: Compact solver geom names can carry a Newton index suffix

- **Symptom:** RTX 4050 `test_lab5_compact_ids_and_contact_sync` failed with `solver geom 'box_geom' was not found`. Lab 5 CUDA cycle itself passed.
- **Root cause:** Newton 1.9 `SolverMuJoCo` appends `_<orig_geom_index>` to compact geom names, for example `box_geom_64`. The CUDA test matched only an unsuffixed leaf.
- **Fix:** Match leaf token with optional `_\d+` suffix in `_solver_geom_id`, body lookup, and equality lookup. Lab 5 contact checks already accept `box_geom` as a substring.
- **Takeaway:** Compact solver names are not the bundle names. Accept Newton prefixes and the trailing index suffix.

## L-020: CUDA weld updates must reach Warp device arrays

- **Symptom:** RTX 4050 Lab 6 M4/M5 lifted the box, then the box slipped and tumbled when the `+Y` carry started. Host `eq_active` was true while Warp `eq_active` stayed false.
- **Root cause:** `set_weld_relpose` and `set_weld_active` wrote only host `eq_data` / `eq_active`. Warp simulation reads `mjw_model.eq_data` and `mjw_data.eq_active`. The next `get_data_into` copied the stale device flags back onto the host.
- **Fix:** On non-CPU backends, assign the updated solver weld row and flag into the existing Warp arrays in place. Keep the captured CUDA graph unless the device pointer changes. Index with the solver weld id, not the bundle id.
- **Takeaway:** A host equality write is not a CUDA weld update until the Warp arrays used by the solver change.
