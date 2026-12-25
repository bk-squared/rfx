### Fixed — S-parameters, their gradients and the network tools do not depend on the strength of the drive or on the number type of a table (#PR)

- The reverse gradient of a lumped or wire port's `s_params` was NaN in single precision where the
  spectrum of the port current fell below about 1e-19: a small model, a short record or a weak
  source. The lumped, wire, microstrip, mixed, waveguide and Floquet readers and the reference
  probe of the material fit now share one division. It scales by a power of two first and has no
  fixed floor.
- Waveguide S with `normalize="flux"` read zero or NaN for a weak drive in single precision, because
  it put each power in watts first. It now divides powers that carry their own scale. The two-run
  `normalize=True` reader no longer compares the incident wave with a fixed floor.
- `network_quality_metrics` and, under `jax.jit`, `renormalize_power_waves` computed in the integer
  type of their input. Products wrapped around, and an active network could pass as passive.
- `deembed_thru`, `deembed_series_impedance` and `deembed_line_segment` returned NaN for a device
  that transmits nothing from port 1 to port 2, such as an isolator turned round.
- `ntff_sweep` returns the frequencies it integrated at. It returned the requested ones, which the
  recording box had rounded to single precision, so a phase slope between close samples was wrong.
