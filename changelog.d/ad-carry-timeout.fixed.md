### Fixed — AD memory reports propagate forward trace timeouts (#PR)

- `estimate_ad_memory()` and `explain_ad_memory()` now propagate the original
  `TimeoutError` when tracing the forward carry times out. Other trace failures
  still report `ADMemoryUnavailable` with the original cause.
