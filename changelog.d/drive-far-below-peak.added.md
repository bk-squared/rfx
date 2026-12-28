### Added — a run names the drive that is far below its own peak at a frequency you asked for (#PR)

- `run()`, `forward()` and `optimize()` compare the frequencies you name (S, a waveguide port, a DFT plane,
  a flux, far-field or current-moment monitor) with the spectrum of the driving `GaussianPulse` or `ModulatedGaussian`.
  Below −40 dB of the pulse's peak they warn (`drive_far_below_peak`), with the level and a pulse that drives the band.
- On a 1.4 GHz patch driven by `GaussianPulse(1.41e9, 0.3)`, whose peak is at 0.3 GHz, S11 differed from a 160 ns
  record by 0.086 at 40 ns and 0.034 at 80 ns, and the only advice was a longer record. `ModulatedGaussian(1.41e9, 0.5)`
  differs by 1.6e-4 at 40 ns.
- No waveform and no result changes. The automatic pulse stays silent up to `freq_max`, where it is 39 dB down.
- Two preflight messages and `compute_rcs` no longer call a pulse's `f0` its centre frequency.
