### Fixed — Interrupted radiation pattern exports preserve earlier CSV files (#PR)

- `export_radiation_pattern` now replaces the destination only after the CSV
  write succeeds. A failed write leaves an existing file intact or a new
  path absent. The destination directory must be writable.
