### Fixed — Training archives retain each sweep sample's time step (#PR)

- `export_training_data` now writes `dt` in seconds with shape `(n_samples,)` for
  ordinary and vmapped sweeps. Use `dt[i]` as the sample spacing of `outputs[i]`.
  Unequal time steps are allowed, including for rows with a shared S-parameter
  frequency axis. Older archives and sweeps without timing data lack this key.
