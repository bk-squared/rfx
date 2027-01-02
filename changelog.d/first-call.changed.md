### Changed — the first result comes sooner on a CPU than in 2.0.0 (#PR)

- Set-up of materials, absorber and graded mesh runs in NumPy instead of compiling a program for each operation and shape.
  Medians of eight fresh processes on a Mac mini (Apple M6, 12 cores): the first `run()` went from 1.6 s in 2.0.0 to 0.7 s
  for a dielectric box, from 3.7 to 2.4 s for a line with two ports and from 2.4 to 1.5 s for a dispersive box with a far field.
- The first `jax.jit` gradient after a run went from 1.4 to 1.1 s, from 1.9 to 1.5 s and from 1.9 to 1.6 s.
- `scipy` and `h5py` load where they are used: `import rfx` takes 0.56 s there, and 0.94 s in 2.0.0.
- This change keeps every bit of a declared model's results. A `float64` NumPy array given to `forward()` as an override is
  now rounded to `float32` before any average, unless `jax_enable_x64` is on. `mu_r_override` and graded meshes were
  averaged partly in `float64`: a record can move by 2e-5 of its peak. A GPU sets up as before.
