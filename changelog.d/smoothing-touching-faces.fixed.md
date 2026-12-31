### Fixed — subpixel smoothing where bodies touch, lie level or run into each other (#PR)

The first four faults are new since 2.3.1; no release has them.

- With `subpixel_smoothing`, a rod in two pieces with a plate between them in drawing order could fill the plate again:
  where the first piece ended inside the plate, an edge had 8.3 instead of 3.5 (#4004). What is drawn later now covers it.
- A block with sides flush to its host gave wrong cells beside the shared side for many cell sizes, 7.5 instead of 4.8.
- On a graded mesh a cell that a box fills to its end had too low a permittivity, 7.1 instead of 9.0.
- `jax.grad` of `compute_smoothed_eps` by a face level with another body's face was 4 to 10 times too small. It is now the
  slope of the two bodies pushed into each other.
- On a graded mesh a body could also change cells beside its edges and corners that it does not reach, in 2.3.1 as well: 3.4
  instead of 1.0 in one drawing. Such a cell now keeps what it holds.
