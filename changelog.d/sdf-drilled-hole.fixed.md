### Fixed — `export_geometry_sdf` leaves a drilled hole open (#PR)

- A vacuum or air shape added after a dielectric, the usual way to drill a hole, was exported solid, so designs with
  holes of different size gave the same array. Shapes are now painted in order, as in a run. Metal stays metal under a
  later vacuum shape, as in a run too.
