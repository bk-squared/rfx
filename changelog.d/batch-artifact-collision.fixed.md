### Fixed — Batch resume tracks case artifacts despite root name collisions (#PR)

- `run_batch_with_manifest` now prefers an existing case-relative artifact over
  a same-named file in the output root. Previously changing the case file could
  leave a one-case sweep skipped with only 1 run instead of the required 2.
- Root-relative fallback and absolute in-root paths remain supported; use an
  absolute path to select the root file when both exist. Run affected older
  manifests once with `resume=False` to rebuild their artifact hashes (#3171).
