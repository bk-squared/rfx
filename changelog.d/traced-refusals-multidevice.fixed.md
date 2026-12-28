### Fixed — a bad traced value on several devices is refused (#2755)

- Inside `jax.jit`, `run(devices=...)` and `forward(distributed=True)` now check the cell Courant limit. A block of
  `eps_r=0.2` returned NaN without a message.
- A body smaller than a cell raises its message inside `jax.jit`. It ended the Python process.
- A Drude or Lorentz medium with traced values, or a Debye medium with a traced strength, runs on several devices
  inside `jax.jit`. An unstable one raises the message of one device. Each was refused before, stable or not.
- The Courant message counts the cells of all devices and gives the time step that is stable for all of them. It named
  only the first device that failed.
- The pole message counts the equal cells of a large block together, also on one device. It counted only one part
  of a block above 8192 cells.
- A negative or non-finite traced `RelativeStrength` raises its message. On a graded mesh it ended the Python process.
- A body that fails two checks at once may name the other one than one device does: a cylinder smaller than a cell on
  a graded mesh is called smaller than one cell, or without a cell.
