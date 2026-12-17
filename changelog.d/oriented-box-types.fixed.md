### Fixed — OrientedBox bounds and mask types (#PR)

- `OrientedBox.mask` now accepts a graded grid in type checks. Bounds describe
  two three-coordinate corners and coordinate masks accept concrete sequences,
  NumPy arrays and JAX arrays. The sampling convention is unchanged.
