### Changed — pull requests that change only non-code paths can run fewer contract tests (#PR)

- CI selects contract files that read changed paths and includes files missing from the measured map.
- Without a usable map all contracts run. Merge batches keep the full suite.
