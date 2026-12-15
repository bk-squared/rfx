### Fixed — Ambiguous material CSV columns are rejected (#PR)

- `load_material_csv` raises `ValueError` naming a repeated header used for
  frequency, real permittivity or the selected loss data. Previously the last
  value silently won. Duplicate unused columns remain allowed.
