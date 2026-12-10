### Changed — the `precision` docstring states that `"float32"` promises float32 field storage only (#PR)

- With JAX's 64-bit mode on, records, accumulators and the TF/SF incident line of a float32 run follow JAX's default dtype (float64 or complex128).
