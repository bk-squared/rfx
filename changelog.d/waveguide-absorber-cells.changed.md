### Changed — the waveguide absorber advisory counts graded cells instead of guide wavelengths (#PR)

- `compute_waveguide_s_matrix` warned when the absorber on a port's axis was thinner than 0.5 λg at the lowest frequency (band centre on the `port_reference_sims` path). It now warns when an absorbing face on that axis has fewer than 8 graded cells.
- Measured: TE10 in WR-90 from 7 to 12 GHz (f/fc 1.07 to 1.83 empty, 1.72 to 2.95 with εr 2.598), on λ0/20, /30 and /40, the graded CPML's own reflection is set by cells; 8 cells reflect −40 dB or less, 6 cells −36.8 to −43.1 dB. At a fixed depth in λg the three meshes differed by more than 6 dB, so the λg rule had no basis and asked for 2 to 14 times the depth needed.
- Outside the f/fc range measured for the port's fill (other fills are not measured), or for a port with any mode other than a single TE10, the advisory says at every depth that the depth needed is not measured. The mesh is not checked.
- Still an advisory: nothing is refused, no default and no absorber grading changes. run() and forward() keep the same 8-layer `thin_absorber` preflight they had.
