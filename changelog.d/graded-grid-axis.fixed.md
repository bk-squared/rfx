### Fixed — Graded grid accessors describe traced values (#PR)

- `NonUniformGrid` now annotates axis names and integer indices consistently
  with `Grid`. Cell widths, dual spacings, node coordinates and face widths
  include JAX arrays in their return types when tracing a profile.
- `shape` and `axis_pads` expose their three integer entries to type checkers.
