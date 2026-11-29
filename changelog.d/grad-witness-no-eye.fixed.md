### Fixed — avoid quadratic identity-matrix allocation in 1-D gradient witness cotangents (#PR)

- `gradient_record_length_witness` now generates one 1-D unit cotangent vector per bin inside the pullback loop instead of allocating an `n_bins x n_bins` identity matrix up front, reducing auxiliary cotangent memory from `O(n_bins^2)` to `O(n_bins)` with bit-identical gradients for scalar, real 1-D, and complex 1-D observables.
