# rfx Validation Scripts

These scripts compare rfx results with analytic calculations, other solvers,
or a second rfx configuration. They are test cases, not tutorials. Start with
`examples/README.md` if you are learning the software.

Each comparison covers the geometry, mesh, frequency range, source, and output
implemented by that script. A passing result does not establish accuracy for a
different setup.

## Run a validation case

Cross-solver comparisons live in `tests/crossval/`, with frozen reference
records and per-case pytest instructions. For the RT/Duroid patch, see
`tests/crossval/rt5880_patch/test_rt5880_patch.py`. The former
`validation/crossval/` scripts, manifest and script exit-code convention were
removed; use the pytest result and the case's stated scope.

When reporting a result, include the script path, commit, geometry, mesh,
frequency range, comparator, and numerical thresholds. Do not generalize a
successful case to a different port, material model, boundary, or mesh without
an applicable comparison.

## Other validation directories

- `crossval/` retains comparison helpers, a frozen phase-identity record and
  Palace setups; see `crossval/README.md`.
- `tmtt_paper/` contains paper-support scripts. Values identified there as
  targets are experiment goals, not measured results. See
  `tmtt_paper/README.md` for the status of each script.
