### Fixed — Failed waveform DC checks point to the calling script (#PR)

- On uniform and graded grids, the warning now identifies the line that called
  `Simulation.run(until_decay=...)` when the waveform DC check failed.
  The warning category, original error and simulation results are unchanged.
