### Fixed — uniform-grid runs no longer retain precomputed H update coefficients (#PR)

- Compute the H update coefficients within the time step, removing three whole-grid arrays and twelve CPML face-window products from retained loop inputs.
