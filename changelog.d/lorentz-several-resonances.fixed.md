### Fixed — `fit_lorentz` returned another material for some exact tables of two or three resonances (#PR)

- The fit started from evenly spread resonances only and could stop at a wrong set. In 88 random exact tables with the
  background given, the loss at a resonance was off by more than 10 % in three (up to 61 %), once without a warning.
  A start from a ratio of two polynomials is now tried as well: all 88 come back to 1e-11, with the background given or
  free. Every resonance there has a damping below twice its frequency; overdamped oscillators are not unique, and
  another sum with the same table can come back. On tables with 1 % noise the weighted residual is the same or lower.
- A fit whose weighted RMS residual exceeds 0.1 now warns, as `fit_debye` does.
- **Changed results:** a fit of two or more resonances, or with a free background, can return other poles where the new
  start is better.
