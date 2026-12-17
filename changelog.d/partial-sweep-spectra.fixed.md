### Fixed — Sweep exports reject incomplete S-parameter data (#PR)

- `export_training_data` previously omitted all spectra if one sample lacked
  S-parameters. It now raises `ValueError` before writing. Supply S-parameters
  for every sample or omit them from all samples.
