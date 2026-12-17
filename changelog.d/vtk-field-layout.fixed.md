### Fixed — Check field layouts before writing VTK files (#PR)

- `save_field_vtk` now raises `ValueError` before writing if a component
  has a different shape from the grid. Flat vectors with one value per
  point in VTK order (x varying fastest) remain supported.
