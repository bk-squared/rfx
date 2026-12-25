### Fixed — a source built from raw arrays on the cut of a periodic axis reads the cells on both sides (#PR)

- `make_source(amplitude_kind="current")`, `make_j_source` and `make_port_source` read the
  permittivity of one side only when they sat on the cut of an axis that the grid declares periodic.
  Between permittivities 1 and 9 the drive was 5 times too strong. Sources declared on a
  `Simulation` were right.
