### Changed — waveguide absorber-depth advisory counts graded cells, not guide wavelengths (#PR)

- `compute_waveguide_s_matrix` now warns when an absorbing face on a port's
  propagation axis has fewer than 8 graded cells. Before, it warned below half
  a guide wavelength, which asked for many times the depth needed: in WR-90 at
  7-12 GHz, at 8 cells the absorber's reflection stayed below -48 dB on every
  counted bin of three meshes (lambda0/20 to /40) and two fills, and a depth in
  guide wavelengths did not carry across meshes. The warning says when the
  band (judged against the port's own fill), the fill, the mesh or the port's
  modes lie outside that measured range. The separate band-centre warning on the `port_reference_sims`
  path is removed; the same advisory now covers it. Still an advisory: nothing
  is refused and no default changes.
