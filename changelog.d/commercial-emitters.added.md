### Added — a design as a CST Studio Suite or HFSS script (#PR)

- `rfx.interop.emit_cst_script(document)` writes a Python script for CST Studio Suite 2026.0, and
  `rfx.interop.emit_hfss_script(document)` a PyAEDT 1.4.0 script for an open AEDT 2026 R1 session. Each builds the
  model, runs it and exports Touchstone and far-field files. `plan_cst_projection` and `plan_hfss_projection` return
  the plan without writing a script.
- Same model, own mesh: solids keep rfx's painting order, and the script's header lists every approximation. A part
  that a tool cannot take raises `UnsupportedDesignFeature` with its reason.
- Run so far in both tools: one waveguide model with metal fins. Lumped and microstrip ports, sheets and open faces
  have not been run in either.
