### Fixed — subpixel smoothing where bodies touch, lie level or run into each other (#PR)

The first five faults are new since 2.3.1; no release has them.

- With `subpixel_smoothing`, a rod could fill a plate drawn between its two pieces again: 8.3 instead of 3.5 (#4004).
- A block with sides flush to its host gave wrong cells beside the shared side for many cell sizes, 7.5 instead of 4.8.
- On a graded mesh a cell that a box fills to its end had too low a permittivity, 7.1 instead of 9.0.
- `jax.grad` of `compute_smoothed_eps` by a face level with another body's face was 4 to 10 times too small.
- `jax.jit` with a traced size did not finish compiling beside many neighbours or periodic images, as with six pads on a board.
- In a compiled call a body that reaches a cell only by rounding no longer changes it: a board that starts on a grid plane
  took the smoothed side from a rod below it, 1.0 instead of 1.36, in 2.3.1 as well.
- On a graded mesh a body could change cells beside its edges that it does not reach, 3.4 instead of 1.0, in 2.3.1 as well.
