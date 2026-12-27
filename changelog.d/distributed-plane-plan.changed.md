### Changed — the records of several devices come from the shared measurement plan (#PR)

- `run(devices=...)` and `forward(distributed=True)` read DFT planes, flux monitors, the far-field
  box and the current-moment monitor from the plan the one-device paths read. No value, memory use
  or step time changes.
