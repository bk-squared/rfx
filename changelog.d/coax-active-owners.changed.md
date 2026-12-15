### Changed — Coax sampling and recording share channel selection (#PR)

- A coax port without voltage channels stays in the plan and takes no samples.
  The sampler and voltage recorder now select the same active ports in plan order.
  Frequency bins, recorded voltages and port limits are unchanged.
