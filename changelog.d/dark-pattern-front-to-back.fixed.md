### Fixed — `front_to_back_ratio` gives NaN for a pattern without any field, and the antenna readers square a weak field in double precision (#PR)

- `front_to_back_ratio` read +inf where neither hemisphere has any field, for example around a
  closed metal box, so a structure that radiates nothing passed every front-to-back limit. It gives
  NaN there. A pattern with field in one hemisphere only still gives +inf or −inf.
- `antenna_gain`, `antenna_efficiency`, `half_power_beamwidth`, `front_to_back_ratio` and
  `radiation_pattern` squared a complex64 field in single precision, and from a peak field of about
  1e-20 downwards the square is rounded to zero. They square it in double precision.
