### Fixed — Graded `forward()` warns on NaN or Inf (#PR)

- Single-device and distributed solves now emit one `AccuracyWarning` when
  probe samples or measured S-parameters contain NaN or Inf in eager execution.
  The returned arrays are unchanged.
