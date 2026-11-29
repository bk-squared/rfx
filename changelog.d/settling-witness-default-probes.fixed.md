### Fixed — include default `settling_probe_info=None` probe witness when combining settling verdicts (#PR)

- `build_settling_witness` now includes a non-absent probe witness when
  `probe_info is None` (select all probe columns) instead of dropping it
  whenever S-port rows are present.
- Explicit `probe_info=()` still excludes probes, and `probe_info=None` with
  no probe `time_series` still leaves S-port verdicts intact.
