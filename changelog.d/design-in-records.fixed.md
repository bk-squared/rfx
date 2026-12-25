### Fixed — files that describe a run hold the whole design (#PR)

- `save_simulation_dataset`, `save_experiment_report`, `export_geometry_json`
  and the artifact bundle listed a few settings by hand. A thin conductor, a
  dispersion pole or a mesh profile could leave no trace in the file (#1961).
- Each of these files now also holds the design document as `design`;
  `rfx.interop.simulation_from_design` rebuilds the model from it. If the
  document cannot hold the model, `design_missing` gives the reason.
- The entries that were there before are unchanged.
