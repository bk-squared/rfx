### Fixed — Result exports report failed field reads (#PR)

- Optimization files, experiment reports and simulation datasets read each
  selected result property once. A failed property no longer silently drops
  a field or substitutes a different history or time step.
