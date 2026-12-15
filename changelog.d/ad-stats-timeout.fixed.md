### Fixed — Compiled AD memory estimates propagate device statistics timeouts (#PR)

- `estimate_ad_memory(compiled=True)` now propagates the original `TimeoutError`
  when reading device memory statistics before or after compilation. Missing
  or invalid byte counts still raise `ADMemoryUnavailable`.
