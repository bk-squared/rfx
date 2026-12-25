### Fixed — `axial_ratio`, `polarization_sense` and `polarization_tilt` no longer depend on the strength of a single-precision far field (#PR)

- The products of the two components were formed in the precision of the input. Below about 1e-19 V s they
  were rounded to zero, so a circular wave from `compute_far_field_jax` read 60 dB and hand 0. They are formed
  in double precision now. `compute_far_field` returns double precision and was not affected.
