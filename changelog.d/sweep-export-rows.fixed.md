### Fixed — Reject unpaired sweep samples before saving training data (#PR)

- NPZ export now raises `ValueError` before writing if the output has no
  sample axis or the number of samples differs from the parameter count.
  Previously, two output samples could be saved with only one input row.
