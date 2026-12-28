### Fixed — the memory estimate of a design box counts the step index and the far-field phases as stored (#PR)

- With `design_box`, the growth of `estimate_ad_memory()`, `explain_ad_memory()` and `plan_ad_memory()` per step left
  out the index of the step, 4 bytes per step for the whole run however it is segmented. It is now counted, unless
  `checkpoint=True` is used without segments, where the estimate is an upper bound as before.
- With a far-field box the six faces share one phase, 32 bytes per step and frequency. JAX 0.12.1 keeps it once per
  face. The estimate counts six from that version on, and one on the versions rfx installs with. JAX 0.12.2 keeps
  whole-grid arrays at every step (#3654), which the estimate does not count.
- On an 8 × 8 × 8 window in 16 segments with one frequency the estimate now grows by 774 bytes per step on jax 0.11.1
  and by 784 on 0.12.1, where the compiled programs grow by 775 and 784. It was 770 on both. No solver result changes.
