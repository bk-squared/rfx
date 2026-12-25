### Fixed — convergence reports without a limit, and writes that failed partway (#PR)

- `ConvergenceResult.summary()` and `.plot()` no longer show an "Extrapolated value" when the three finest meshes show no trend. They give the reason instead (the metric turns back, or its change shrinks more slowly than order 0.5) and show differences from the finest mesh. An order that was assumed, not measured, is marked. The new field `diagnostics` holds how the order was chosen.
- A write that fails partway no longer destroys the earlier file for Touchstone files, surrogate training data, artifact reports and scenes, the raw microstrip record and `rfx plot` figures.
