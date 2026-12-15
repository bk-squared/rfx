### Fixed — Avoid copying inspection data for terminal reports (#PR)

- After geometry inspection, terminal readback skips the retained inspection arrays it would discard. Both execution modes keep the caller's geometry available for reuse.
