### Fixed — float32 pole storage in eager S matrices and material fitting with JAX x64 enabled (#PR)

- `extract_s_matrix`, `extract_s_matrix_wire` and `differentiable_material_fit` now keep Debye and Lorentz polarization in float32 alongside float32 fields. On a PEC box with one pole block, the largest absolute changes were 6.14e-8 in lumped reflection, 5.96e-8 in the two-wire matrix and 7.75e-7 in the normalized fit spectrum.
- With x64 off the same outputs were bit-identical. Refs #3282.
