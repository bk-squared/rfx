### Fixed — gain and efficiency are NaN where no input power is known (#PR)

- `antenna_gain`, `antenna_gain_dB`, `antenna_efficiency` and `export_radiation_pattern` put 1e-30 in place of an
  `input_power` that was NaN, zero or negative, and returned a finite number that grew with the drive. They return
  NaN at that frequency and warn with its value. Results with a positive power are unchanged.
