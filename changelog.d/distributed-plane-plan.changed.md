### Changed — the records of several devices come from the shared measurement plan (#PR)

- `run(devices=...)` and `forward(distributed=True)` read DFT planes, flux monitors, the far-field
  box and the current-moment monitor from the plan the one-device paths read. No value, memory use
  or step time changes.
  Setup with a large current-moment monitor takes longer: 5.7 s instead of 3.1 s for a slab of
  112 x 112 x 6 mm with 2 mm blocks.
