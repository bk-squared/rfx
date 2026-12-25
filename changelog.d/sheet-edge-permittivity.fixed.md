### Fixed — a resistive sheet on a board's surface reads the edge's own permittivity (#PR)

- A sheet declared with `add_thin_conductor(..., surface_impedance_f0=...)` took the
  permittivity and conductivity of one cell, where the field update takes the mean
  of the four cells around the edge. On a grounded board of εr 4.4 with a 377 ohm
  sheet the frequency of no reflection was 6.3, 3.2 and 1.6 % off on 6, 12 and 24
  cells through the board. It now reads the update's own values.
- Good conductors are unchanged: their loss does not depend on the permittivity.
