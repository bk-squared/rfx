### Fixed — Preserve PNGs and close screenshot figures on export errors (#PR)

- `save_screenshot` closes the geometry figure it receives even when a
  component, overlay or save fails. It publishes the PNG only after saving
  succeeds. The destination directory must be writable.
