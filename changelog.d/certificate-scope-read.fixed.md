### Fixed — unreadable compiled scope metadata invalidates an AD memory certificate (#PR)

- A declared scope property that raises `AttributeError` now produces
  `scope_mismatch` even if another scope alias matches. Missing and `None`
  values still allow the next alias.
