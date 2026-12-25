### Fixed — `run()` checks the whole S-matrix it returns for passivity (#PR)

- With `compute_s_params=True` every lumped or wire port is driven in turn, but the check read the columns of the
  ports declared with `excite=True` only. A passive port silenced or weakened the warning for the same S.
