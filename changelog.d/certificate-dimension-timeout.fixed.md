### Fixed — AD memory certificates propagate interrupted dimension reads (#PR)

- A timeout while iterating an array shape or converting a dimension to an integer
  now reaches the caller of `ad_memory_compiled_certificate`. Invalid dimensions
  still produce the existing incomplete or mismatched scope report.
