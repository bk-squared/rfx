### Fixed — with JAX x64 on, `compute_waveguide_s_matrix()` keeps the Debye/Lorentz carry float32 under `precision="float32"` and `"mixed"` (#PRNUM)

- The waveguide S-matrix solve allocated the pole polarization carry in float64 under `jax_enable_x64` next to float32 (or float16) fields, unlike `run()`. On a two-port guide with one pole block the S-matrix moves to the float32-carry values by 2.4e-7 (Debye) and 4.6e-7 (Lorentz) of its peak at `"float32"`, and by 2.4e-3 and 1.1e-3 at `"mixed"`.
- `precision="float64"` keeps its float64 carry. Results with x64 off do not change. Same cause as #3282.
