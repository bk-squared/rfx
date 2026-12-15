### Changed — `compute_floquet_s_params` says beside its S that the record end cannot be judged (#PR)

- Its result carries `tail_status = "cannot judge"` and `tail_reason`. The helper reads accumulated DFT planes,
  which hold no time record, so no poles after the source ends can be identified and the record-end tail cannot
  be bounded. Its S11 and S21 are unchanged; they now never come back without that statement.
- The two entries are Python strings: a function under `jax.jit` or `jax.vmap` returns only the numeric entries.
