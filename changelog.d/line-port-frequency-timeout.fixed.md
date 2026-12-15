### Fixed — Preserve timeouts when reading line-port frequencies (#PR)

- Microstrip and coaxial frequency reads now propagate the original `TimeoutError`.
  Previously these interruptions were reported as non-concrete frequencies.
