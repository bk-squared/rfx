### Fixed — the settling witness checks its own record copies against the identification memory bound before making them (#PR)

- With many probes over a long record, the witness used to make several
  complex128 copies of every recorded channel before
  `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES` was consulted. With 8,000 probes and
  2,000 steps that added 1.33 GB, 21 times the record, and lowering the bound
  did not remove it. The witness now estimates those copies from the record's
  shape and reads `undetermined` with the estimate ("stage 0") when they exceed
  the bound. It also makes two fewer copies.
- Verdicts under the bound are unchanged.
