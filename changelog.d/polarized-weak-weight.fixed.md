### Fixed — `add_polarized_source` keeps a weight that is far below the other (#PR)

- A weight at or below 1e-10 of the pair was dropped without a message, so a component asked for
  200 dB or more below the main one was not radiated. Only a weight below 1e-15, the rounding of a
  cosine or sine, is dropped now.
