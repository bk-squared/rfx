### Fixed — `sensitivity_truncation_error` in half precision (#PR)

- For float16 arrays the estimate was too small or zero far from resonance, and infinite at the largest detunings:
  at 3500 half-widths a record with 1.1 % error read 0.96 %. It is now formed in float32 and rounded once.
  Results for Python numbers, float32 and float64 are unchanged.
