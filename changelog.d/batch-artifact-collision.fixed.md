### Fixed — Batch resume tracks case artifacts despite root name collisions (#PR)

- `run_batch_with_manifest` now binds case-local artifacts ahead of root
  namesakes. On resume, a case whose own artifact changed could previously
  be skipped instead of rerun when a same-named file existed at the output root.
- Check affected manifests for an artifact path without its case-folder prefix
  while the case folder contains a file of that name. Rerun the batch once
  with `resume=False` to rebuild artifact paths and hashes (#3171).
- Root-relative fallback and absolute in-root paths remain supported; use an
  absolute path to select the root namesake explicitly.
