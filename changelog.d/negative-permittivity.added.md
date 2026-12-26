### Added — preflight names a sphere or cylinder of negative permittivity, whose staircase absorbs the wrong power (#PR)

- A Drude sphere at permittivity -4.3 absorbed 2.5, 1.9 and 1.6 times the
  power on its cross-section with 10, 14 and 20 cells in the radius. Mie
  gives 0.50, and extrapolating the three meshes gives 1.35.
  The notice gives the cells in the radius and the frequencies where the
  permittivity is negative. The solver is unchanged.
- The known limitations say how far the error reaches and what to use instead.
