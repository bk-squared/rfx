### Fixed — A timeout while reading the host mapping limit reaches the caller (#PR)

- If reading `vm.max_map_count` times out, the next solve retries the check.
  Missing or malformed limits remain silent and a low limit still warns
  at most once per process.
