### Fixed — `Stackup` leaves no vacuum above an inner copper plane (#PR)

- `to_shapes()` placed each inner plane one copper thickness, 35 µm on the
  standard board, below the laminate above it. A 50 ohm trace on the 4-layer
  board was solved as 62 ohm. Planes now stand on the laminate faces.
