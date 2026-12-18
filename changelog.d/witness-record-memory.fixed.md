### Fixed — the settling witness admits its record copies against the identification memory bound, and a probe-only `forward()` skips it (#PR)

- A `forward()` that reads no S-parameter, DFT-plane, NTFF, flux or
  current-moment output no longer computes the settling witness, which there
  only fed those outputs' warnings. Probe series are unchanged.
- Before it copies any record, the witness estimates its record copies from
  the shapes, nine complex128 copies of every sample, and reads `undetermined`
  ("stage 0") when they exceed `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES`.
  Before, the copies were made first. At the default 4 GiB this refuses above
  about 30 million samples (10,000 probes over 3,000 steps).
