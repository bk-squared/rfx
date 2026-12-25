### Fixed — the AD memory estimate counts what a Kerr material keeps for the gradient (#PR)

- With a `chi3` material and `checkpoint=False` or segments, `estimate_ad_memory`,
  `plan_ad_memory` and `explain_ad_memory` returned the numbers of the same model without
  `chi3`. The compiled gradient needed 4 to 6 times that, so an approved plan could run out of memory.
- The estimate now reads the tape of a step from the gradient itself. Models without `chi3`
  keep their numbers, and so does the default per-step checkpointing.
