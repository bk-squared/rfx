### Fixed — AD memory reports propagate metadata timeouts (#PR)

- A timeout from a context object's `to_json()` now reaches the caller of
  `ad_memory_preflight()` or `ad_memory_compiled_certificate()`, including
  through nested dictionaries and lists. Invalid JSON still raises a
  preflight `TypeError` or yields an incomplete certificate scope.
