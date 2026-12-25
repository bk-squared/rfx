### Fixed — the openEMS export accounts for every entry of the design document (#PR)

- A sheet from `add_pinned_sheet` was missing from the script, and no message
  said so (#3640). The export now refuses it by name. A comparison made with
  such a script compared two different structures: repeat it.
- An entry of the document that the export does not read is refused by its path.
- A setting openEMS has no counterpart for, such as `cpml_kappa_max` or the
  probe cells of a microstrip port, is listed with the reason in the script's
  header.
