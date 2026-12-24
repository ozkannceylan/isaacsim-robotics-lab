# MuJoCo Port TODO

## Done

- [x] Add primitive UR5e, probe, table, and obstacle MJCF files
- [x] Implement kinematics, runtime backends, capture, demos, and benchmark
- [x] Pass CPU kinematics and demo gates
- [x] Fix Newton name lookup, contact sync, cube path, ViewerGL arrays, and raw force gate
- [x] Exclude UR5e self-contacts, parse MJCF timestep, and reject silent CUDA/Newton fallbacks
- [x] Add English and Turkish docs

## Laptop follow-up

- [ ] Run the three demos with `--backend newton --device cuda`
- [ ] Record one headless ViewerGL clip per demo
- [ ] Run `benchmark.py` on CUDA and CPU
- [ ] Confirm `mjw_data` contact-force reads on the laptop Newton build
