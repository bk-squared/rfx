### Fixed — run()'s preflight warning listed info items that preflight() does not warn about (#PR)

- The preflight `AccuracyWarning` ("preflight found N advisory issue(s)") that `run()`, `forward()`, `optimize()`,
  `topology_optimize()` and the S-parameter calculators raise through the shared gate now lists exactly the
  report's warnings not already delivered as a realization warning, in order. Info items stay in
  `preflight().infos`, `result.diagnostics` and the `[PREFLIGHT]` line.
- A PEC sheet off its declared node plane (info `sheet_plane_realized`): one advisory line fewer (2 to 1 on a
  10 mm PEC cube). A lossy thin film on a PEC domain face (info `dc_film_pec_face`): no advisory (1 to 0).
- A sheet whose plane ties at a half cell still reports `sheet_plane_realized` as a warning, in the advisory.
- Unknown severities still count as warnings; realization warnings and blocking errors are unchanged.
