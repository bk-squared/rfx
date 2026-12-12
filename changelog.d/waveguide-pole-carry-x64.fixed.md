### Fixed — with JAX x64 on, `compute_waveguide_s_matrix()` keeps the Debye/Lorentz carry float32 under `precision="float32"` (#3282)

- The waveguide S-matrix solve allocated the pole polarization carry in float64 under `jax_enable_x64` next to float32 fields, unlike `run()`. On a two-port guide with one pole block the S-matrix moves by 2.4e-7 (Debye) and 4.6e-7 (Lorentz) of its peak to the float32-carry values.
- `precision="float64"` keeps its float64 carry. Results with x64 off do not change.
