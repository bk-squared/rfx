### Fixed — refuse drives outside the selected 2-D polarization (#PR)

- Uniform `run()` and `forward()` refuse a drive that would excite fields
  omitted by the mode's energy stop. For a normally incident plane wave in
  `2d_tez`, use `polarization="ey"`. The default `"ez"` still drives `2d_tmz`.
