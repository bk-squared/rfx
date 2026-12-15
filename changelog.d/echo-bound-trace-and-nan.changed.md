### Changed — `echo_delay_bound(sim=)` is refused inside `jax.jit`; a NaN bound never passes a record (#PR)

- `echo_delay_bound(grid, sim=sim)` reads a concrete declaration on the host.
  Called inside `jax.jit` it now raises `NotImplementedError`, whatever JAX's
  constant-folding setting, and names `Result.settling_echo_bound`, which
  `run()` and `forward()` attach. The low-level `materials=` form is unchanged.
- `with_echo_bound` judges a record whose bound is NaN as undetermined, with
  the reason "echo delay bound is NaN", instead of passing or failing it.
