### Fixed — oblique `compute_rcs` on a grid of four cells along z (#PR)

- The returned cross section belongs to a strip two cells high. On four cells the collecting
  surface was one cell high, and the result was 6.02 dB too low. It now has two cells there
  too. Fewer than four cells are refused, because the surface does not fit.
