### Changed — fixed-record ring-down can use multiple devices in one process (#PR)

- `run(devices=..., ringdown=...)` and `forward(distributed=True, ringdown=...)` now connect completion probes to the existing global owner joins for one wire port plus probes on uniform and graded wrapped meshes, and probe-only graded legacy runs.
- Uniform traced port S and checkpoints keep their existing restrictions.
- NTFF retains the same run's finite-record accumulators; far-field tail completion is not included.
- On a uniform mesh, `forward()` now returns snapshots and their physical axes with fixed-record completion in one call when `start_step=0`.
- Fixed a multi-device failure when decoding uncertainty estimates for filtered ring-down records. Each device now receives the estimates and identification mask.
