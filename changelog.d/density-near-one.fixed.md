### Fixed — a relaxed metal density near one keeps its weak remainder with `pec_occupancy_model="kottke"` (#PR)

- An edge between four cells of density x lets (1 - x)^4 of the field update through. That number was
  formed as 1 - (1 - (1 - x)^4), so single precision read it 12 % too large at x = 0.98 and as zero at 0.99,
  together with its gradient. Only the weak field inside the block was affected; the field outside it was right.
