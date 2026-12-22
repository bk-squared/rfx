### Added — Compute realized gain and radiation efficiency from a lumped or wire port (#PR)

- Attach `meter = rfx.port_power(sim, port=0)` before `run()` or `forward()`.
  Use `meter(result, freqs).available` for realized gain and `.accepted`
  for radiation efficiency.
- The meter appends one E probe per live port cell after existing probes, or after
  `forward()`'s default column per declared port when the model has no probe.
  Accepted power stays negative when an undriven load absorbs energy.
