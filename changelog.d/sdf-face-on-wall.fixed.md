### Fixed — `export_geometry_sdf` measures to a face that lies on a domain wall (#PR)

- A shape touching a metal or magnetic wall was exported as if it had no face there: 1 mm inside the wall face
  of an 8 mm box the distance read 7 mm, on every sample spacing. Signs and outside distances were right. A
  shape at an absorbing or periodic face still goes on through it, as in a run, and so does one that fills the
  height of a 2-D model.
