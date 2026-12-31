### Fixed — two faults of subpixel smoothing that no release had (#PR)

- With `subpixel_smoothing=True` or `"full_tensor"`, three or more cylinders of one material whose numbers differed only
  in their last digits could all be left out, without a message (#3995). At least one of them now stays.
- `compute_smoothed_eps` under `jax.jit` or `jax.grad` could give a few cells another permittivity, without a message,
  where a traced face of a `Box` lay exactly on a half cell (#3998): 1.6 instead of 1.3 in 12 cells of one drawing.
