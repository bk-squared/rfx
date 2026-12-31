### Fixed — a `run()` in a closed box no longer copies all fields at every step on some GPU grid sizes (#PR)

- Without an absorber, the GPU compiler could join the H and the E update into
  one kernel that cannot write in place. The two updates are now kept apart.
  Fields, records and gradients keep every bit.
- With an absorber, on several devices and on a CPU the compiled step is
  unchanged.
