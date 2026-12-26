### Fixed — `water_20c` holds the relaxation time of water at 20 °C (#PR)

- It held the value near 25 °C. For a given field its loss at 2.45 GHz was
  11 % too small, and its real permittivity was 9 to 11 % too high from 20 to
  40 GHz.
