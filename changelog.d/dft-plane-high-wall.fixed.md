### Fixed — a DFT plane at a high wall reads the field inside the box (#PR)

- `add_dft_plane_probe` at a high non-periodic wall, or less than half a cell inside it,
  returned zeros for the magnetic field along the wall and the electric field normal to
  it. The stored entry there lies half a cell outside the domain.
- The plane now takes the last entry inside the domain, as `add_probe` at the same
  coordinate does. Interior planes, periodic axes and crops keep their indices.
