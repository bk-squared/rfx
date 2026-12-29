### Fixed — Save declared waveguide walls (#PR)

- A saved full-aperture guide now refuses a declared open side wall by name
  after import. Previously a uniform guide could run with that wall replaced
  by PEC. Older guides without `boundary.faces_declared` keep their defaults.
- An open plane wave added after import now keeps the periodic sides of scalar
  CPML and distinguishes them from explicitly declared absorbing faces.
- CST, HFSS and openEMS exports accept the boundary marker on supported
  designs. CST and HFSS still refuse a guide spanning an absorbing side.
