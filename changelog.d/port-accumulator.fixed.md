### Fixed — Compensate port-spectrum accumulation in run and forward (#PR)

- `Simulation.run()` and `Simulation.forward()` retain compensation across port-spectrum scans, chunks and device-local partials, including indexed subgrid lumped spectra.
- `s_accumulator_roundoff` reports the arithmetic discrepancy between compensated live sums and the float64 sum of the same record; it may increase or decrease and is not physical accuracy.
- Eager `SParamProbe` updates, `extract_s_matrix`, `extract_s_matrix_wire`, `probe_loop`, `UniformSlabPorts.update`, `update_floquet_dft` and `update_overlap_dft` accumulate directly; `Simulation.run()` and `Simulation.forward()` use compensated accumulation.
- Measured in float32 on JAX 0.10.2 CPU: driver-vs-eager dump parity max|S_driver - S_eager| was 1.25e-7 (lumped) and 2.17e-7 (wire), both well below the 2e-3 parity bar.
- Active-case `Result.s_params` movement max|S_compensated - S_direct| was 5.96e-8 to 3.13e-7 across measured active lumped, wire, voltage-lock (uniform/graded wire/lumped), and no-RLC golden-forward cases.
