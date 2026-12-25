### Changed — `run()` returns lumped and wire-port S on periodic axes (#PR)

- `run(compute_s_params=True)`, and `run()` with no S argument where it forms S, no longer refuse a
  lumped or wire `add_port` on a model with periodic axes, on one device, uniform or graded. Without
  `reference_plane_cells` each driven column equals `forward(port_s11_freqs=...)` with that port driven.
  A port whose current loop crosses the seam reads the centred cell's S11 (measured difference 1.6e-6).
- `run(s_param_n_steps=...)` alone is an explicit S request on the graded mesh too: two driven lumped
  ports return their S-matrix instead of S=None.
- On a graded mesh with a periodic axis and all-lumped ports, one of them driven, `run()` with no S
  argument now returns S on 50 frequencies. Before, S was None. Each further port adds one solve;
  `compute_s_params=False` keeps the old run.
