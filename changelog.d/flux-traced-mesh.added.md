### Added — the power through a flux monitor can be differentiated in a dimension on a graded mesh (#PR)

- `forward()` with traced cell widths returns the flux of `add_flux_monitor`, whole plane or finite region, on one device and
  on several. It was refused, so only a material could be optimized for transmitted or radiated power on such a mesh. Each
  traced axis needs `nominal_profiles=`.
- A region whose edge lands on another node than on the declared widths stops the run in every calling mode.
- Fluxes on a mesh with fixed widths keep every bit.
