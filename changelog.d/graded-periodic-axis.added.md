### Added — on a graded mesh the cells along a periodic axis may be unequal (#4037)

- An array with a narrow gap can have fine cells at the gap and coarse ones in the rest of the period, on x, y or z, in
  `run()` and in `forward()` on one device. Before, such a profile was refused and the whole axis took the gap's cell.
- The last cell lies beside the first, and every part of the model reads that pair: the fields, materials, ports,
  sheets, films, wires, wall loss, flux and far field. A structure moved by whole cells together with its mesh gives
  the same result.
- Warnings about a large step between neighbouring cells, and about a source, port, sheet or film on such a step, now
  cover the last and the first cell too.
- The automatic mesh runs with a periodic z axis. A layer at the end of the period gave a resonance within 0.06 % of a
  mesh of 200 equal cells.
- On a published bandpass surface with 0.15 mm gaps in a period of 5.8 mm, the four band edges agree with openEMS on the
  same cells within 0.003 %, and with the HFSS curve in the paper within 0.5 %.
- A profile traced along a periodic axis is still refused, and so are Bloch phases, a Floquet port and several devices.
