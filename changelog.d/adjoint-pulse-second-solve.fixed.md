### Fixed — `forward(gradient="adjoint")` in single precision runs for close frequencies on every processor (#PR)

- The real pulse that starts the adjoint run comes from nearly dependent equations when its bins lie close together over
  a short record. For 6.4 and 8.4 GHz over 32 steps its error was 0.86e-4 to 0.99e-4 against a tolerance of 1e-4, and
  AMD EPYC 7763 and Ryzen processors refused the model (#3899). The pulse is now solved once more for the difference
  that is left; the error there is 0.15e-4. No gradient that ran before was wrong.
