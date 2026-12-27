### Changed — a traced shape size or metal mask is refused by name instead of a zero derivative or a JAX error (#PR)

- `forward(pec_mask_override=)`: a derivative with respect to a number-valued mask is refused. It was exactly zero without
  a notice, although the metal changes the result. `pec_occupancy_override` and `design_occupancy_override` carry it.
  `jax.jit`, `jax.vmap` and derivatives of other inputs beside a mask work as before.
- Traced sizes of `Via` and `CurvedPatch`, traced points of `PolylineWire`, traced `Grid` arguments and a shape with a traced
  size in `add_thin_conductor(shape=)` and `add_wall_loss(shape=)` raise `TracedStaticInput`, which names the input. A shape class of your own is not checked.
- `LorentzPoleMap(omega_0=)` works under `jax.jit`, and so does `run(n_steps=)` with a traced `dx_profile`, `dy_profile` or
  `dz_profile`.
