### Fixed — the settling witness admits its record storage against the identification memory bound, and a probe-only `forward()` skips it (#PR)

- A `forward()` that reads no S-parameter, DFT-plane, NTFF, flux or current-moment
  output no longer computes the settling witness. On a `forward()` result the
  witness only feeds the warnings for those outputs. Probe series are unchanged.
- With many probes over a long record, the witness made several complex128
  copies of every recorded sample before `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES`
  was read, so lowering the bound did not remove them. Before it touches any
  record, the witness now estimates that storage from the shapes, eight copies
  of every sample, and reads `undetermined` with the estimate ("stage 0") when it
  exceeds the bound. At the default 4 GiB bound this refuses records above about
  34 million samples, for example 10,000 probes over 3,400 steps, which used to
  be judged at that memory cost.
- Under the bound the witness computes exactly as before.
