### Fixed — a source, a lumped element or the absorber on an impedance sheet acts through the sheet's own update (#PR)

- A sheet declared with `surface_impedance_f0` steps its edges with its own coefficients. A
  current source or a lumped R, L or C on such an edge used those of the medium without the sheet.
  A source on a copper sheet at 3 GHz was 15 000 times too strong on 1 mm cells, and the field
  depended on which end was driven.
- Where a sheet runs into the CPML, or shares an edge with an incident wave or a waveguide port,
  the current that these add now enters the same way. It was lost at the sheet before.
- Same rule on uniform, graded and multi-device runs. A sheet with none of these on its edges
  gives the same numbers as before.
