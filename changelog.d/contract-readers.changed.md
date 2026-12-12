### Changed — pull requests that change only non-code paths can run fewer contract tests (#PR)

- CI selects contract files that read changed paths using measured reads and literal paths. New and modified contracts always run.
- Without a usable map all contracts run. Merge batches keep the full suite.
