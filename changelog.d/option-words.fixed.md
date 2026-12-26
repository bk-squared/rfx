### Fixed — a misspelled cylinder axis, smoothing or conformal word, or boundary key is refused by name (#PR)

- `Cylinder(axis=...)` takes `"x"`, `"y"` or `"z"`. `"Z"`, `2` and any other
  value built a cylinder along x without a message: in a metal box of
  30 x 24 x 20 mm, a 14 mm rod drawn along z gave a lowest resonance of
  6.365 instead of 5.031 GHz.
- `subpixel_smoothing` takes `False`, `True`, `"full_tensor"` or
  `"kottke_pec"`, and `conformal_pec` takes `None`, `False`, `True` or
  `"cut_cell_floor"`. Another word, `"off"` among them, was solved as `True`.
- A boundary given as a dictionary refuses a key it does not know, such as
  `hi_thicknes`, which was dropped.
