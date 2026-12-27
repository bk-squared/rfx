### Fixed — conformal PEC: the medium, its loss and the field on an edge that metal shortens (#PR)

- **Results change** in `run()`, `forward()` and `compute_waveguide_s_matrix` where a metal face solved with conformal PEC lies off a grid plane.
- A cell whose centre lies in a metal `Box` held what was drawn there, air as a rule. It now holds the medium drawn at the
  centre of the part that the metal leaves free. Cavity with εr 4 under a lid 6.4 cells high: resonance 8.30 % high
  before, within 0.001 % now. A gap drawn between the dielectric and the metal stays. 2-D grids are unchanged.
- The conductivity on a cut edge now follows its open length, as the permittivity did. Relaxation rate over σ/ε in boxes 3 to 2.6 cells high: 1.000 to 0.836 before, within 0.0001 of 1 now.
- Point probes, field planes and snapshots return the field on a cut edge; it was too small by the open share. A sum of E
  over whole cells needs the voltage: multiply a plane by its new `open_fraction`. Fluxes, port voltages, S and far fields keep their values.
- A source with `amplitude_kind="field"`, and a Floquet port, now add their field on a cut edge too: an impulse of 1 on an
  edge 60 % open reads 1. Current sources and port drives are unchanged.
- A material override acts on these cells as on any other. A design document marks the probes of `port_power()` with `edge_voltage`.
