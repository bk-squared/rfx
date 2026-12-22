### Fixed — a wire-port radius runs with subpixel smoothing (#PR)

- On one device, uniform or graded, `run()` and `forward()` accept a wire-port
  radius with `subpixel_smoothing=True` or `"full_tensor"`.
- They refuse it, before stepping, with `"kottke_pec"`, conformal PEC, a traced
  permittivity or cross terms on the pin's edges, and where the smoothed
  permittivity on the pin and its four neighbours differs from the plain edge mean.
- Graded runs and the graded S-matrix scans accept only `False`, `True` and
  `"full_tensor"`. A `"kottke_pec"` request there ran as the diagonal smoothing.
- The 1 % size check reads a Box's fill per axis on fully filled lines. Standalone
  `preflight()` checks the cell mask and says so.
