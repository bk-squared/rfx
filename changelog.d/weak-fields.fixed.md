### Fixed — `directivity` under `jax.jit` or `jax.grad`, `compute_rcs_jax` and the Floquet S-parameters no longer depend on the strength of the source (#PR)

- `directivity` squared the field in single precision before it was normalized: a weak source read a
  wrong value, or −100 dBi, and its gradient was NaN from a peak field of 1e-10 downwards. Each
  frequency is now scaled by one power of two first, which adds no rounding.
- `compute_rcs_jax` squared the scattered and the incident field before it divided them, so a weak
  plane wave read zero area and a zero forward derivative. Both are scaled by powers of two first.
- `compute_floquet_s_params` and `extract_floquet_modes` divided by 1e-30 where the incident
  amplitude was smaller, so size and phase of S were wrong. They divide by the complex amplitude
  itself. A frequency without an incident wave now gives NaN: leave it out of sums and losses.
