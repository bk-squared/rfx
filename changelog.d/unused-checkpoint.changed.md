### Changed — Simulation.run warns when a host loop ignores checkpoint=True (#PR)

- With `checkpoint=True`, `until_decay` on either mesh and `until_identified=True`
  on a graded mesh now issue one `ConfigurationWarning` per run. Results are
  unchanged. Omit `checkpoint` on these paths to silence the warning.
