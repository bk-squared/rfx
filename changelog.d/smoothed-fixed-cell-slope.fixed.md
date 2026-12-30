### Fixed — a derivative by a fixed cell under a smoothed body no longer returns a wrong number (#PR)

- With `subpixel_smoothing` and a window declared by `NominalProfile(cells, traced_cells=(first, last))`, a derivative by the
  width of a cell outside the window ignored that the body above it moves (#2755). In a box with a layer of permittivity 3
  the resonance changed by +0.001 per mm where -0.094 is right. `jax.jvp` now stops and names the cell. `jax.grad`
  returns NaN for the cells that hold a smoothed body in place, and the other entries are unchanged.
- A design that reaches the window through a mask over all cells now gets NaN. Use `widths.at[first:last].add(delta)`.
- A Box or a Cylinder along the axis that is drawn past a metal or magnetic wall keeps its smoothing on a traced mesh. It was
  refused, although no surface of it is left inside. With `mu_r` other than 1 it is still refused at a magnetic wall.
