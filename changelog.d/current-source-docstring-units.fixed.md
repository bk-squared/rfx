### Fixed — the current-source docstrings give the waveform in A·m, not amperes (#PR)

- `help()` on `rfx.model.source_coefficients.current_source_samples` and `make_current_source` said the waveform is a
  current in amperes; the code divides it by the cell volume, so it is a current moment in A·m, as the docs and
  `rfx/api/_source_semantics.py` already say. A reader who set the waveform to a current in amperes
  drove a source smaller by the element length.
  No result changes.
