# Cross-solver comparisons moved

Current cases live in `tests/crossval/`, with frozen reference records and
per-case pytest instructions. The former numbered comparison scripts and manifest
were removed. See `docs/public/guide/benchmarks.mdx` for the current public cases.

Remaining files:

- `comparators/realized_conductors.py` checks realized conductor geometry.
- `comparators/spectral_features.py` estimates sub-bin spectral extrema.
- `_issue812_phase_identity/regate_evidence.json` is a frozen phase-witness record.
- `palace/` contains the patch mesh generator and FEM configurations; see `palace/README.md`.
- `patch_xband/rfx_tier1_shielded.py` solves the shielded Tier-1 resonances of the X-band
  patch record, `docs/crossval/patch_xband_4solver.md`.
