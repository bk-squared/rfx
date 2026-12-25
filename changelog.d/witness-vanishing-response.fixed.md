### Fixed — `gradient_record_length_witness` shows a response that vanishes in the longer record (#PR)

- With `floor_frac=0` a value or a derivative that went to zero was listed with a change of 0 in
  `value_rel_change`, `grad_rel_change` and the summary. It reads infinity now, as the verdict already did.
  The verdict and every number with the default floor stay as they were.
