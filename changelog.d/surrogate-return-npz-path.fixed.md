### Fixed — return the actual `.npz` path written by `export_training_data` (#PR)

- `export_training_data` now appends `.npz` when `output_path` does not end with `.npz` (including dotted stems such as `synthetic.v1` -> `synthetic.v1.npz`), so the returned `Path` matches the file written by `np.savez`.
