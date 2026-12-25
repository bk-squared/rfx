### Fixed — `polarization_sense` gives 0 for a linearly polarized wave (#PR)

- The sign of a rounding residue was returned as a hand: equal E_theta and E_phi read
  +1, -1 or 0 depending on their common phase and on the machine.
- A direction whose circular part is within the rounding of the recorded fields (an axial
  ratio above 130 dB) is linear and returns 0. Every other wave keeps its hand, a nearly
  linear one too: read `axial_ratio_dB` beside it.
