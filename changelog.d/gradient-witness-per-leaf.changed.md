### Changed — `gradient_record_length_witness` judges each parameter leaf as well as the whole gradient (#PR)

- Per frequency bin, `worst` is the larger of each leaf's largest element change over that leaf's largest
  gradient (floored at `floor_frac`, default 1e-3, of the bin's largest gradient; `leaf_rel_by_bin`) and the
  whole-vector `‖g_long − g‖ / ‖g_long‖` (`rel_by_bin`); `worst_form` says which decided.
- A change on one element of N comparable ones used to read about 1/√N of its size: one element of a
  1000-element leaf moving 5 % read 0.16 % and passed a 1 % bar; it now reads 4.8 % and fails.
- A non-finite gradient fails with `worst = nan`.
- The record ratio `ceil(factor * n_steps) / n_steps` must lie in 1.5–2, or the call raises `ValueError`.
