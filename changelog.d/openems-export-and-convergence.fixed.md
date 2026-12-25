### Fixed — openEMS exports keep absorbers and magnetic walls, and mesh studies follow one resonance (#PR)

- Boxes, axial cylinders and PEC sheets that rfx continues through an absorber
  reach the outer mesh line of the exported script (#3830), and so do the holes cut in them.
  What cannot be continued is refused or named in the header.
- A `pmc` face lies where rfx has it. It was half a cell inside the model. Ports on
  different magnetic walls, or on and off one, are refused.
- Exported S-parameters are power waves at each port's `impedance=`, on its feed plane, as in rfx
  (#3829). With unequal port impedances a passive device could appear to have gain. For microstrip
  ports the script now solves for S over all drives. The wave sent back by the resistor of the
  undriven port counted as S: 0.09 in S11 for a 60 ohm line between 50 ohm ports.
  `port_references` in the JSON lists the declared, the drawn and the measured impedance.
- A flat PEC box lies on the mesh plane where rfx solves it. Drawn 0.01 cell off that plane, it was
  missing from the openEMS model.
- A port on the last mesh node drives the last edge inside the mesh, as in rfx. The export
  added a cell and moved the wall. A microstrip port that leaves the mesh is refused.
- With ten ports or more the S names have a separator (`S11_1`). `S111` stood for two of them.
- The export refuses a design that rfx itself refuses to build. Half a microstrip on a
  magnetic wall is refused by name; it stopped with an internal error.
- `quick_convergence(metric="resonance")` could compare a different mode on each
  mesh (#3832). It follows the strongest one of the finest; see `resonance_band`.
