### Fixed — openEMS exports keep absorbers and magnetic walls, and mesh studies follow one resonance (#PR)

- Boxes, axial cylinders and PEC sheets that rfx continues through an absorber
  reach the outer mesh line of the exported script (#3830). What cannot be continued is
  refused or named in the header.
- A `pmc` face lies where rfx has it. It was half a cell inside the model.
- Exported S-parameters are power waves (#3829). With unequal port impedances a passive
  device could appear to have gain.
- `quick_convergence(metric="resonance")` could compare a different mode on each
  mesh (#3832). It follows the strongest one of the finest; see `resonance_band`.
