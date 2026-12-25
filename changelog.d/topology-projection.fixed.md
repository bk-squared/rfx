### Fixed — Topology optimization keeps the projection used to evaluate a design (#PR)

- Without an explicit schedule, projection starts at the region's
  `beta_projection` and skips lower continuation values.
- After a failed update, the returned design uses the last successful
  sharpness. If no step succeeded the initial projection is returned.
