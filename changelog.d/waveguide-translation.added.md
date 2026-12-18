### Added — Differentiate a waveguide reflection with respect to transverse port position (#PR)

- In `forward()` on a graded grid, two interior windows can move a pinned aperture
  and its walls together for either transverse direction. Leave a fixed cell
  on each side, keep the time step fixed and give the two windows equal
  and opposite changes in total width.
- Use a fixed-length record and declare the nominal widths at the point
  where you take the derivative. Every waveguide must move with that pair.
