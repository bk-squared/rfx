### Changed — an optimizer or a sweep notes the way out where a traced value stops it (#PR)

- `optimize`, `progressive_optimize`, `topology_optimize`, `gradient_check`, `quick_convergence`,
  `convergence_study`, `minimize` and `vmap_material_sweep` run a loop on the host. Where a call
  inside `jax.jit`, `jax.vmap`, `jax.grad` or `jax.jvp` fails because JAX hides a number, the error
  keeps its type and now carries a note: call the function outside the transform, and transform
  `forward()` to differentiate or batch the model.
- `minimize` refuses a traced `x0` or `bounds` by that name; it called them not finite.
