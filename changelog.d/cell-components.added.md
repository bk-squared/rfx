On one device, `Simulation.forward()` accepts `rfx.CellComponents(x, y, z)`
for relative permittivity (`eps_override`) and conductivity (`sigma_override`)
on uniform and graded grids. Each E edge averages its own component over
the adjacent cells. All three arrays can be differentiated independently.
Repeating one array three times preserves the single-array result bit for bit.
