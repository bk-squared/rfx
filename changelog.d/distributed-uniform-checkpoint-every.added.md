### Added — Gradients in less memory on several devices, uniform mesh (#PR)

- `forward(distributed=True, checkpoint_every=n)` now runs on a uniform mesh, as it did on a graded one. A gradient keeps
  one state per `n` steps and computes the steps between again. At 80 steps with `n=9` its temporary memory falls to
  about a third (XLA's estimate, two simulated devices). Calls without the option are unchanged.
- `optimize(distributed=True)` now runs on a uniform mesh. Every such call was refused before, because it asked for
  `checkpoint=True`.
