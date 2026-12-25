### Fixed — a pole map keeps the damping of a thin layer beside a dense one with a much larger rate (#PR)

- `drude_pole_map` and `LorentzPoleMap` built the damping of every edge as a difference against the densest
  cell of the whole map. In single precision a large collision rate there rounded a small one elsewhere off,
  down to zero: the resonance of the thin part then lost its decay. The mean uses the cells of the edge alone now.
