### Fixed — Name each mode of a filled waveguide after its own field (#PR)

- `solve_waveguide_modes` could return a mode under another mode's name when two
  cutoffs lie close together. On WR-90 with 20 cells across and a filling of
  eps_r 4 and mu_r 2, TE21 and TM21 both came back as (3,0). Cutoff, beta and
  field were right. The names now come from the eigenvalues of the grid itself.
