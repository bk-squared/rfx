### Fixed — unreliable compact sources now stop reciprocity gradients (#PR)

- `gradient="adjoint"` could reverse a gradient when closely spaced monitor
  frequencies included unused bins or when all 50 default bins contributed.
  The backward pass now checks each real source against every requested bin.
  Errors above 1e-4 in float32 or 1e-12 in float64 relative to the largest
  target at each location, and nonfinite spectra, cause a refusal even under JIT.
  Increase `n_steps`, space the frequencies farther apart, or use `gradient="autodiff"`.
