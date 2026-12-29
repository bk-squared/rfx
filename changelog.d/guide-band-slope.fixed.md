### Fixed — waveguide phase slope where the mesh limit meets Nyquist (#PR)

- The derivative of a guided wave's phase was wrong where the highest frequency the mesh carries lies at the Nyquist
  frequency of the time step or just below it: for the cutoff by 151 % and more beside it, and by about 0.5 % at 1e-10
  below. Values are unchanged to rounding.
- These derivatives, and those of a jitted loss through smoothed contacts on a mesh that is traced, no longer stop with a
  dtype error.
