### Changed — Coax voltage and its derivative share the same edge selection (#PR)

- Both voltage readers now prepare the same Ex edges and lengths between the
  realized conductors. The NumPy reader retains complex128 precision and the
  JAX reader retains the field precision. Aperture checks are unchanged.
