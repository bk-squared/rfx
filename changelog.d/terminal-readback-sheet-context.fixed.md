### Fixed — terminal readback sheet context ownership (#PR)

- `Simulation.port_terminal_readback()` and lumped-port terminal preflight now
  read surface-impedance sheet edges through `rfx.model.conductors`
  (`root.sheet_operator`, `RealizedConductors.sheet_context`, and
  `SheetConductors`) rather than calling `build_sheet_impedance_ctx` directly,
  keeping sheet context construction inside `rfx/model/conductors.py` without
  changing readback results.
