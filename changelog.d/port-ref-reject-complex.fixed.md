### Fixed — reject complex reference impedances in `renormalize_power_waves` before float64 conversion (#PR)

- `_concrete` now preserves complex inputs without casting them to `float64`
  (avoiding silent imaginary-part truncation and `ComplexWarning`).
- `renormalize_power_waves` now raises `ValueError` for complex `z_from` or
  `z_to` in both concrete and traced (`jax.jit`) calls.
