### Fixed — Material fits preserve gradients at a match and with weak probes (#PR)

- A zero phase weight disables phase derivatives even at zero reflection.
- Both probe normalizations now differentiate through weak references without
  squaring a tiny denominator. The normalization floor and spectra are unchanged.
