### Fixed — Compensate port-spectrum accumulation in run and forward (#PR)

- `Simulation.run()` and `Simulation.forward()` retain compensation across port-spectrum scans, chunks and device-local partials, including indexed subgrid lumped spectra.
- `s_accumulator_roundoff` reports the arithmetic discrepancy between compensated live sums and the float64 sum of the same record; it may increase or decrease and is not physical accuracy.
- Eager `SParamProbe` updates, `extract_s_matrix`, `extract_s_matrix_wire`, `probe_loop`, `UniformSlabPorts.update`, `update_floquet_dft` and `update_overlap_dft` accumulate directly; `Simulation.run()` and `Simulation.forward()` use compensated accumulation.
