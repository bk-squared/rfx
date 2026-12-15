### Fixed — SDF export propagates timeouts during mask evaluation (#PR)

- `export_geometry_sdf` now propagates `TimeoutError` when reading a shape mask or
  converting it to an array. Other mask failures still identify the affected geometry.
