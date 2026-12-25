### Added — the substrate permittivity under a microstrip port can be a design variable (#PR)

- `add_msl_port(mode="uniform")` with a traced `add_material(eps_r=...)` under it now runs
  through `compute_msl_s_matrix` under `jax.grad`, `jax.jvp` and `jax.vmap`. The line that S is
  referred to follows the live permittivity. With `eps_r_sub=` that line stays at the value given.
- Automatic probe counts are integers taken from the permittivity, so a traced substrate needs
  `n_probe_offset=` and `n_probe_spacing=`; without them the declaration is refused by name.
- `mode="laplace"` still refuses a traced permittivity at the feed, now by name.
