### Fixed — Default lumped-port S on uniform and graded meshes (#PR)

- On one or several devices, `run()` now returns all 50 default S bins for each
  lumped-port pair, even with multiple drives or only passive loads. This includes
  a single passive port. Uniform multi-device runs now accept passive lumped loads.
- A lone driven port uses the main record. Other lumped sets add one solve per
  port. Passive columns use the default Gaussian pulse and ignore any supplied
  waveform, as `add_port` warns; 2.3.1 used it on one device. S of a record that
  has settled stays the same. Main fields and V/I records keep the declared drives.
- `compute_s_params=False` skips S and retains those records. A plain source
  beside lumped ports disables default S with a warning.
- On one device, a two-port lumped scan now returns S inside `jax.jit` on both meshes.
