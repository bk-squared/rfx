### Added — `Simulation.forward()` takes per-component cell permittivity and conductivity through `rfx.CellComponents` (#PR)

- On one device, `Simulation.forward()` accepts `rfx.CellComponents(x, y, z)` for relative permittivity (`eps_override`) and conductivity (`sigma_override`) on uniform and graded grids.
- Each E edge averages its own component over the adjacent cells.
- All three arrays can be differentiated independently.
- Repeating a floating array preserves its dtype and JAX weak typing.
- Component volumes stay separate from lumped loads, so they retain digits that a single array can lose when a load is added and subtracted.
- Integer and boolean inputs now use the model's floating precision on both paths.
