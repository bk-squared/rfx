### Added — Compute realized gain and radiation efficiency from a lumped or wire port (#PR)

- Attach `meter = rfx.port_power(sim, port=0)` before `run()` or `forward()`.
  Use `meter(result, freqs).available` for realized gain and `.accepted`
  for radiation efficiency. On a probe-fed patch both agree with openEMS within 0.22 dB and 0.006.
- Declare the port's `radius` when you compare realized gain between meshes: without it the feed's
  reactance, and with it the mismatch, changes with every refinement.
- The meter appends one E probe per live port cell after existing probes, or after
  `forward()`'s default column per declared port when the model has no probe.
  Accepted power stays negative when an undriven load absorbs energy.
