### Fixed — Preserve the frequency labels of sweep results (#PR)

- Training data export now rejects conflicting frequency vectors before writing
  the NPZ file. Previously, the last vector could relabel earlier samples.
  Stacked S-parameters accept matching vectors or no vectors at all.
