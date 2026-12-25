### Fixed — a lumped inductor or series RLC beside a dielectric no longer amplifies the field with `subpixel_smoothing="full_tensor"` (#PR)

- The element's current changed the field on its own edge only. The full tensor couples that edge
  to its neighbours, so the energy the field lost was not the energy the element took: a 2 nH
  inductor beside a rod of permittivity 8 in a closed box raised the field 81,000 times in
  30 ns. The current now acts on the coupled edges too, and the level stays.
- Two such elements on edges that the tensor couples are refused. Under `jax.jit` the coupling is
  not known while the model is built, so there any two that share a node are refused, in a uniform
  region too. Otherwise elements in a uniform region, the other smoothing options, and resistors
  and capacitors in parallel are as before.
