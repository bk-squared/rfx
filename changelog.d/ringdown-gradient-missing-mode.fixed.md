### Fixed — `gradient_witness` fails when a mode is missing from the record but not from its derivative (#PR)

- On a symmetric structure a mode with its node at the probe or at the source leaves nothing in the
  record. A parameter that breaks the symmetry gives it a first-order part, which the completed
  gradient loses after the end of the record. Gradients wrong by 35 to 95 % passed the check with
  0.001 or less, because both completions ended at the same sample.
- `s_params_long` and `probe_spectra_long` now come from the first `1 - window_start/2` of the record
  (three quarters by default). For those gradients the check reads 0.17 to 0.42 and fails at its bar of 0.01.
- The slope of one pole's frequency or 1/Q (`pole_target=`) has no end of record to compare. With a
  missing mode the check rejects it at most record lengths but not at all: in a box where the slope has
  the wrong sign at 528 of 1192 lengths, it passes at 3. Add a probe off the symmetry plane.
- `s_params`, `probe_spectra` and the checks of `run()` are unchanged. A gradient whose
  record is barely long enough can now fail: lengthen the record.
