### Changed — `subpixel_smoothing` refuses a dielectric body that a traced mesh can move (#PR)

- With a traced `dx_profile`, `dy_profile` or `dz_profile`, smoothing kept a body at its drawn coordinates while the cells
  moved. The derivative was then wrong in size, and in some cases in sign, without a word. `run()` and `forward()` now
  name the body and stop, also for a body that fills the axis up to a metal or magnetic wall, and for one whose end is
  hidden by `jit`.
- Use `subpixel_smoothing=False`, where a body follows its cells. A body keeps its smoothing where the cells up to its end
  stay fixed, declared with `NominalProfile(cells, traced_cells=(first, last))`, and where a Box or a Cylinder along the
  axis starts on fixed cells and reaches an absorber at the end of the declared widths. The cells after a window can
  move, because its total length is not held.
