### Fixed — print node-indexed `pinned_sheet` rows in `fidelity_report(print_report=True)` (#PR)

- `fidelity_report(print_report=True)` now formats node-indexed `pinned_sheet` axis entries (`node_indices`, `realized_lo_um`, `realized_hi_um`, `realized_extent_um`) instead of raising `KeyError: 'declared_um'`, leaving the report schema and metric-declared rows unchanged.
