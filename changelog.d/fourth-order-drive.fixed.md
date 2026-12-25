### Fixed — Fourth-order sources and durations use the field time step (#PR)

- With `stencil_order=4`, a 6 GHz drive now runs at 6 GHz. Sampling and
  current injection use the same time step as the fields.
- With `stencil_order=4`, lumped inductors and series resistors now act at
  their declared values. Before, an inductor acted as 0.73 of its value, so
  its resonance was up to 17 % high, and a series resistor acted as 0.86 of
  its value.
- Period counts cover the requested duration. Explicit step counts stay
  fixed. Use `result.dt` for the sample interval.
