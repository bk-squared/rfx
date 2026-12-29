### Fixed — `compute_rcs` says when its record was too short for the backscatter it returns (#PR)

- A target that still rang when the record ended gave values up to 8.5 dB off without a warning (lossless cube of
  permittivity 38, 1000 steps, against 16000; #2030). `monostatic_rcs` is now judged at every frequency, and one
  `AccuracyWarning` names the frequencies that are not shown to be settled and, for a record too short to tell, the
  number of steps that is enough.
- `settling_db` and `settling_witness` hold the verdict; before, the witness advised a probe that `compute_rcs` cannot
  take. The returned values do not change. The other angles are not judged.
- The far-field check compares its record with the returned field vector instead of each polarization by itself, so an
  empty polarization at oblique incidence no longer refuses a correct record.
