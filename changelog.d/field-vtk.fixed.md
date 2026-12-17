### Fixed — Keep field VTK files intact on export failure (#PR)

- `save_field_vtk` publishes the file after the ASCII or PyVista writer
  finishes. A component or writer error leaves earlier files intact and new
  paths absent. The destination directory must be writable.
