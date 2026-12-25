### Fixed — Material sweeps respect overlapping volumes and keep the same targets with a flux monitor (#PR)

- `vmap_material_sweep` preserves the last dielectric placed in each cell.
  Sweeping a host with εr = 2 no longer doubles the first current-driven Ez
  inside a later insert with εr = 4.
- A bare property varies all placed non-PEC materials except exact vacuum,
  including library materials and initially lossless dielectrics. Use
  `"host.sigma"` to change only the host.
- Run each value separately if conductivity crosses the PEC threshold.
