### Fixed — Optimization objectives select the requested samples and preserve probe energy ratios (#PR)

- With JAX x64 enabled, a query 100 Hz above the midpoint of 4 and 6 GHz
  selects 6 GHz even if the objective was created before x64 was enabled.
- `maximize_bandwidth` ignores out-of-band NaNs and returns NaN for an empty
  band. Check the loss before using its gradient.
- Probe and wave-decomposition objectives reject out-of-range indices.
- Probe energies use at least float32 before squaring. Sixteen float16 samples
  of 64 now give a finite squared sum of 65,536.
- `steer_probe_array` preserves the power ratio under a common drive scale.
  An empty, silent or nonfinite suppressed window returns NaN.
