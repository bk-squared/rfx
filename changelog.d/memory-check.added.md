### Added — A run that cannot fit the memory is refused before it starts (#PR)

- `run()`, `forward()` and the calls that compute an S-matrix of waveguide, microstrip, mixed or coaxial ports compare
  the record and the mesh with the memory of the machine before the first large array. `vmap_material_sweep()` and a
  run with `until_identified=True` compare the mesh only. Above everything the machine can hold, they raise
  `RfxRefusal`, which names the cause: the number of time steps, or the number of cells and the smallest cell in each
  direction.
- The count is a lower bound of what every such run stores, so a run that fits is never refused. Typical causes are a
  frequency given in Hz where GHz was meant, and a tiny gap that makes every cell of a uniform mesh small.
- A record above the memory without paging gives the same text as a `ConfigurationWarning`; for a mesh only
  `preflight()` warns. A gradient whose stored steps are estimated above it warns too and names `checkpoint_every=`.
- `preflight()` reports the same findings under the codes `record_memory` and `cell_memory`; `gradient_memory` appears
  only in `forward()`.
- A preflight finding with measured numbers carries them in `PreflightIssue.values` (value, unit, limit) and the parts it
  concerns in `PreflightIssue.subject_names`; both are in its JSON form.
