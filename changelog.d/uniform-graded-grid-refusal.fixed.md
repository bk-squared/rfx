### Fixed — the low-level uniform-grid entries refuse a non-uniform grid instead of stepping it (#PR)

- `rfx.run`, `rfx.run_until_decay`, the waveguide extractors in
  `rfx.measurement.waveguide_s`, `extract_s_matrix` and `extract_s_matrix_wire`
  accepted a `NonUniformGrid` and stepped it with the uniform update (scalar
  `dx`). With a 3×3×3-cell σ = 1e7 S/m stamp on a z-graded grid, `rfx.run` reached
  max |E| 2.6e23 after 800 steps against 3.1e-5 on a flat profile; in a separate
  unstamped 200-step run, `extract_s_matrix_wire` read |S21| 0.0116 against 0.0030.
  `run_until_decay`'s default monitor, and both eager extractors without `n_steps`,
  failed with an `AttributeError`. Each now refuses a non-uniform grid by name
  before any field step; `Simulation.run()` and `forward()` are unchanged. Report: #3475.
