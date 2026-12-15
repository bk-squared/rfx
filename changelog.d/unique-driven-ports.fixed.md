### Fixed — V/I replay rejects duplicate driven ports (#PR)

- Repeated entries in `driven_port_indices` now raise `ValueError` before two
  records can write the same S-matrix column. Unique subsets and reordered
  drives keep their previous results.
