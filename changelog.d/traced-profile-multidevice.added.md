### Added — gradients with respect to a graded mesh profile run on several devices (#PR)

- `forward(distributed=True)`, also with `ringdown=...`, takes a traced `dx_profile`, `dy_profile` or `dz_profile`
  in one process, with `dt=` pinned and `nominal_profiles` given. The gradient of the ring-down S on two and three
  devices equals the one-device gradient within 1e-4 of its peak.
- On GPUs take the gradient outside `jax.jit`. The support matrix gives the setting that allows it inside.
- A profile that breaks a mesh rule inside `jax.jit` raises the rule's message on every device.
