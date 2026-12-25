### Fixed — saved records, their plots and the openEMS export say what the run solved (#PR)

- `save_simulation_dataset`, `save_experiment_report` and `export_geometry_json` write `boundary_faces`, the
  kind of each of the six faces as the run solves them: periodic beside a plane wave, metal around a waveguide
  whose walls are not declared, `invariant` for z in a 2-D model. Before, a box with only PMC or periodic
  faces was labelled `pec`, and one PEC face among absorbers was not recorded. `boundary` in these files and
  in the artifact bundle is now the kind all faces share, or `mixed`; a box with an absorber on some faces
  only read `cpml` before.
- `save_simulation_dataset` names the field of each probe column in the `components` attribute of
  `output/time_series`, and `rfx plot --quantity time_series` reads it. Before, an H probe was drawn half a
  time step late. A file without the attribute is drawn as before, with a note.
- `replay_smatrix_from_vi_dump` and `save_port_vi_dump_npz` refuse port references that are not finite,
  positive and real. At the conjugate match of 50 + 30j ohm the replayed S read 0.6.
- `compare_replayed_smatrix` fails where a difference or its allowance is not finite. An infinite entry passed.
- `emit_openems_script` writes a single-cell port placed on a high wall into the last cell, the one rfx drives.
  Before, it wrote the port one cell further and moved the wall with it.
