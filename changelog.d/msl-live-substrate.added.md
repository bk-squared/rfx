### Added — the substrate permittivity under a microstrip port can be a design variable (#PR)

- `compute_msl_s_matrix` follows a traced substrate in uniform port mode under
  `jax.grad`, `jax.jvp` and `jax.vmap`. Set `eps_r_sub=` to fix the reference line.
- A traced substrate requires explicit `n_probe_offset=` and `n_probe_spacing=`.
- `mode="laplace"` still refuses a traced permittivity at the feed, now by name.
- A half strip reads the substrate inside either magnetic wall. In a 40 mm box at 9 GHz,
  upper-wall S11 changed from 0.583 + 0.146j to 0.410 − 0.052j, matching the lower wall.
- Each batch member fits its own line. At 6 GHz with εr = 12 after 2.2, β changed from
  221 to 358 rad/m and Z0 from 19.23 − 18.35j to 22.99 + 6.36j Ω on a 32 mm board.
- Checkpoint requests now reach `forward()` even without `eps_override`. Conflicting options raise an error.
  Drives using `forward()` refuse `report_every` because they cannot report progress.
