### Fixed — `compute_rcs` no longer leaves out a part of the target (#PR)

- A target partly outside the total field got no incident wave there. Of two equal dielectric
  cubes in line with the wave only one answered: 6 dB too low forward, 42 dB too high backward.
  Such a target is now refused, with the cells the wave covers.
- A larger `ntff_offset` moves the y and z faces of the collecting surface towards the target.
  A face could cut the target (6 dB too low) or pass it (56 dB too low). The call now names the
  face and the largest `ntff_offset` that encloses the target. Other results are as before.
