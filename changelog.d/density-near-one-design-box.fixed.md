### Fixed — a relaxed metal density near one keeps its weak remainder in `design_occupancy_override` (#PR)

- The factor of an edge between cells of density x in a design box was formed as 1 - (1 - (1 - x)^4), as with
  the Kottke model: 12 % too large at x = 0.98 in single precision and zero at 0.99, together with its gradient.
  The box takes the product now, as `pec_occupancy_override` already did.
