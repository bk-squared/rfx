### Added — A run that cannot fit the memory is refused before it starts (#PR)

- `run()`, `forward()` and the S-matrix calls for waveguide, microstrip, mixed and coaxial ports compare the record and
  the mesh with the memory of the machine before the first large array. `vmap_material_sweep()` and a run with
  `until_identified=True` compare the mesh only. Above everything the machine can hold they raise `RfxRefusal`, which
  names the number of time steps, or the number of cells and the smallest cell in each direction.
- The count is a lower bound of what such a run stores, so a run that fits is not refused. Typical causes are a frequency
  in Hz where GHz was meant, and a tiny gap that makes every cell of a uniform mesh small.
- A record above the memory without paging warns; so does a gradient whose stored steps are estimated above it, and it
  names `checkpoint_every=`. For a mesh only `preflight()` warns.
- `preflight()` uses the codes `record_memory` and `cell_memory`; `gradient_memory` appears only in `forward()`.
