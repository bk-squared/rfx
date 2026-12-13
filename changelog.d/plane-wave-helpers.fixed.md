### Fixed — Fresnel illumination and Floquet scan angles (#PR)

- `extract_fresnel_from_planes` ignores cells below 1e-12 of peak incident power.
  With 60% dark cells and a magnitude ratio of 0.3 elsewhere, the default
  estimate rises from 0.0 to 0.3. An empty band or dark plane raises `ValueError`.
- `inject_floquet_source` raises `NotImplementedError` for nonzero `theta_deg`
  or `phi_deg`. Set both to zero for a uniform pulse. Simulation ports are unchanged.
