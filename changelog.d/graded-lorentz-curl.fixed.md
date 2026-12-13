### Fixed — graded Lorentz fields agree across Arm CPU device counts (#PR)

- On a graded Lorentz box with float32 fields and JAX x64 enabled, splitting
  the grid across two CPU devices moved the 300-step Ez trace by up to
  1.03e-5 of its peak. The traces now match on the affected Arm CPU.
  Default precision and the material update are unchanged.
