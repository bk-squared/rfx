### Changed — the settling check counts a static field and names a probe it cannot judge (#PR)

- A static field left by a soft source with a net time integral, such as `ModulatedGaussian`, used to get `pass` although
  spectra, planes and flux missed several percent of it at any record length. Its share now counts at each frequency
  for every probe (`static_share_per_bin`), and the message says to change the pulse. For DFT planes, flux and far fields the
  run warns with the share that a pulse that has ended leaves missing close to its source.
- A probe below 1 % of the strongest probe of its component at every frequency read was left out without a word. If it does
  not pass alone, the check now reads `undetermined` and names it; `left_out_records` lists such probes.
- `compute_waveguide_s_matrix` judges junctions with ports on two axes, which always read `undetermined (source end is
  unavailable)`. After a run with `n_steps=` the message no longer advises `num_periods`.
