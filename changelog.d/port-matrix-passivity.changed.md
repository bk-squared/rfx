### Changed — `validate_port_smatrix` checks simultaneous port drives (#PR)

- A largest singular value above `passivity_limit + passivity_tol` now triggers
  `passivity_violation` at the worst frequency index. A two-port matrix with
  all entries 0.6 fails with `max_singular_value` 1.2 despite column power 0.72.
  Use `check_passivity=False` to skip this check and compare `max_column_power`
  with your previous power limit.
