### Added — Coaxial ports and full S matrices on graded meshes, the energy of impedance sheets, slab T and R, and the current on a metal sheet (#PR)

- `add_coaxial_port()` runs on one device on a mesh uniform around the feed and graded elsewhere. S11 can be differentiated
  with respect to cell widths in a window of fixed total length clear of the feed, but not to the port's own position.
- `forward(port_s11_freqs=...)` on a graded mesh with several lumped or wire ports returns the full S matrix, one drive per
  port. `run()` on several devices now does so by default too, with one more solve per port. `ringdown=` does not.
- With a far-field box, `run()` keeps the far field of each lumped or wire drive in `Result.drive_fields`.
- `add_energy_windows()` accepts `surface_impedance_f0` sheets, with `thin_conductor[i]` as their loss label.
- `rfx.slab_coefficients(...)` reads the complex T and R of a slab from a run with it and one without it.
- `rfx.sheet_current(sim, sheet, freqs)` reads the current on a zero-thickness PEC sheet or a PEC domain face.
- `add_tfsf_source` at normal incidence, y and z both `"periodic"` with equal cells along them, runs on a `dx_profile` mesh.
