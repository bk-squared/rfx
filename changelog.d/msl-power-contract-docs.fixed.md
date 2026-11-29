### Fixed — align MSL power contract guide and dump docstring with feed-plane S and schema v5 (#PR)

- Document that `compute_msl_s_matrix` shifts returned S from probe 0 to each
  port's declared feed plane (`D_p = exp(-j beta_p L_p)`).
- Document `rfx.msl_nprobe_dump` v5 (`feed_plane_shift`), feed-plane replay of
  v5 dumps, and probe-plane replay of legacy v4/v3 dumps.
