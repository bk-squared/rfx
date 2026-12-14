### Changed — `run()` returns lumped and wire-port S on periodic axes (#PR)

- `run(compute_s_params=True)`, and `run()` with no S argument where it forms
  S, no longer refuse a lumped or wire `add_port` on a model with periodic
  axes, on one device, uniform or graded. The S drives step through the same
  periodic time step as `forward(port_s11_freqs=...)`, and `run()` returns the
  same S as `forward()`. A port whose current loop crosses the periodic seam
  reads the S11 of the untranslated cell within 2e-6 of peak |S11| summed over
  bins. Multi-device runs still refuse periodic axes by name.
