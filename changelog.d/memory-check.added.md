### Added — A run that cannot fit the memory is refused before it starts (#PR)

- `run()`, `forward()` and the calls that solve an S-matrix compare the record and the mesh with the memory of the
  machine before the first large array. Above everything it can hold, they raise `RfxRefusal`, which names the cause:
  the number of time steps, or the number of cells and the smallest cell in each direction.
- The count is a lower bound of what every such run stores, so a run that fits is never refused. Typical causes are a
  frequency given in Hz where GHz was meant, and a tiny gap that makes every cell of a uniform mesh small.
- Above the memory without paging, the same text is a `ConfigurationWarning`. A gradient whose stored steps are
  estimated above it warns too and names `checkpoint_every=`.
- `preflight()` reports the same findings under the codes `record_memory` and `cell_memory`; `gradient_memory` appears
  only in `forward()`.
