### Added — `Simulation.add_energy_windows` accumulates weighted stored energy and per-label Ohmic loss over step windows in one run (#PR)

- Declare `(start, stop, weights)` windows and loss labels; `run()` and
  `forward()` both return `result.energy_windows[name]` with `stored` (one sum
  per window, joules) and `loss[label]` (one Ex, Ey, Ez row per window, watts).
- A loss label is a placed material name or a DC film as `thin_conductor[i]`.
- One fixed-length solve replaces dense field snapshots or one solve per window.
- `topology_optimize()` refuses a model that declares energy windows, because its
  objective would read them over the design; use `run()` or `forward()`.
