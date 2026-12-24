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
