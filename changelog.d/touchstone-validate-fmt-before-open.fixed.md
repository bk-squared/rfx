### Fixed — validate Touchstone `fmt` before opening the destination file in `write_touchstone` (#PR)

- `write_touchstone` now rejects unsupported `fmt` values (outside `RI`, `MA`, `DB`) with `ValueError` before opening `filepath` for writing, preventing truncation of existing files or creation of partial headers.
