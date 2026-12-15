### Fixed — Port validation reports failed property reads (#PR)

- S-matrix normalization reads each selected attribute once. A declared
  property raising `AttributeError` now causes a schema error instead of
  silently selecting an alias or default. Missing and `None` fields still
  allow fallback, and explicit inputs still bypass the corresponding reads.
