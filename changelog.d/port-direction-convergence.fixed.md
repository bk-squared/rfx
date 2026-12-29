### Fixed — Port direction and zero references in mesh convergence reports (#PR)

- The API and openEMS export notes now explain when `add_port(direction=...)`
  matters. It locates wire reference planes. Without them, changing direction
  leaves lumped and wire S-parameters unchanged.
- When no limit can be estimated and the finest mesh gives zero, the table and
  plot show distances from it in the metric's units. A difference of `1e-19`
  now appears as `1e-19` instead of `0.0000%`.
