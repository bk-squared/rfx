### Fixed — the showcase design scripts write their reports again

- `scripts/showcase/design_filter.py` stopped with `TypeError: not JSON serializable: ArrayImpl` when it wrote the settling report,
  because `settling_witness` holds JAX scalars. The writer shared by the showcase scripts now accepts JAX arrays.
