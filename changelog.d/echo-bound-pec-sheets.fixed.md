### Fixed — `echo_delay_bound(sim=)` gives a bound for scenes with PEC sheets and wires (#PR)

- A scene with a zero-thickness PEC sheet or a PEC wire was refused ("passed no
  pec_sheets"). It now gets a τ_max at or above the `settling_echo_bound` of
  every `run()` and `forward()` of the declaration on the same grid: eager or
  under `jax.jit` with only material values traced, with or without
  `subpixel_smoothing`, on a uniform or graded mesh. With a port, lumped RLC
  element, dispersive medium, or a smoothing shape whose eps_r is not a positive
  number, it is refused by name, pointing to `Result.settling_echo_bound`.
- Without sheets or wires the inputs are unchanged; the delay 2D/(c·g) is now
  formed in float64 on the host, so τ_max moves by a few float32 ULP and eager
  and compiled programs return one value.
