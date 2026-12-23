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
