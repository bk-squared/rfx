### Fixed — Preserve snapshot intervals and Richardson errors for small metrics (#PR)

- `load_snapshots` returns the saved snapshot interval even when the file
  contains a grid. An interval of five grid steps now loads as five steps.
  Files with only a grid step still return that step.
- `convergence_study` now detects flat samples relative to the metric scale.
  Scaling a cubic metric by `1e-35` preserves its fitted order of 3 and
  its 12.5% finest-grid relative error, previously reported as zero.
