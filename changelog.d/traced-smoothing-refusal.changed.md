### Changed — `subpixel_smoothing` refuses a dielectric body that a traced mesh can move (#PR)

- With a traced `dx_profile`, `dy_profile` or `dz_profile`, smoothing kept a body at its drawn coordinates while the cells
  moved, and gave a wrong derivative without a word: about zero by the thickness of a layer, and nine times too large for
  a sphere carried along by a stretched cell. `run()` and `forward()` now name the body and stop.
- Use `subpixel_smoothing=False`, where a body follows its cells, or declare with `NominalProfile(cells,
  traced_cells=(first, last))` that the cells up to the body's end stay fixed. The cells after a window can move,
  because its total length is not held.
