### Fixed — `forward(gradient="adjoint")` runs for closer frequencies and shorter records (#PR)

- The real pulse that starts the adjoint run comes from nearly dependent equations when its frequencies lie close
  together over a short record. For 6.4 and 8.4 GHz over a pulse of 32 steps its error was 0.86e-4 to 0.99e-4 against a
  tolerance of 1e-4 in single precision, so rounding decided: AMD EPYC 7763 and Ryzen processors refused the model, others
  ran it (#3899). The pulse is now solved once more for the difference that is left; the error there is 0.15e-4.
- Double precision accepts more such cases too. Still closer frequencies or shorter records are refused as before, and
  near that limit rounding still decides. No pulse that was accepted before missed the tolerance.
