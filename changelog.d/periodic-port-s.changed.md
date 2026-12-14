### Changed — `run()` returns lumped and wire-port S on periodic axes (#PR)

- `run(compute_s_params=True)`, and `run()` with no S argument where it forms
  S, no longer refuse a lumped or wire `add_port` on a model with periodic
  axes, on one device, uniform or graded. For port-cell S (no
  `reference_plane_cells`), each driven column equals
  `forward(port_s11_freqs=...)` with that port driven. On the uniform mesh a
  port whose current loop crosses the seam reads the centred cell's S11
  within 1e-4 of peak |S11| summed over bins (measured 1.6e-6).
- `run(s_param_n_steps=...)` alone is an explicit S request on the graded
  mesh too: two driven lumped ports return their S-matrix instead of S=None.
