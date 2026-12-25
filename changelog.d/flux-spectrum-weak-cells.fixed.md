### Fixed — `flux_spectrum` keeps the power of weakly lit cells in single precision (#PR)

- The power through one cell fell below the smallest float32 number on fine cells and counted as zero, so a
  transmission read too low at some frequencies of a sweep, without a message. The sum is now formed from scaled
  fields, also under `jit` and `grad`. Powers that were right keep every bit.
- The warning about a zero power names the number of frequencies. It came only when every frequency was zero.
