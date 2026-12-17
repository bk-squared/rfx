### Fixed — Check field dimensions before drawing slices (#PR)

- `save_screenshot` and the Matplotlib backend of `plot_field_3d` now
  reject fields whose shape differs from the grid. One extra sample could
  move a central slice by a grid interval. Mismatched three-dimensional
  arrays now raise `ValueError` before drawing the field.
