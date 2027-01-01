### Fixed — the pages lead a board's loss tangent to `constant_loss_tangent`, not to `sigma` (#PR)

- `sigma` is a conductivity in S/m. A datasheet loss tangent typed there is a legal value, so rfx cannot notice it and the
  loss comes out wrong. The materials page has a section for a board from its datasheet, and the other pages with a lossy
  board, the agent guide and the text of `add_material` say the same.
- `examples/tutorials/artifact_report_demo.py` had this mistake: 0.0027, the loss tangent of its laminate, as `sigma`. It is
  5.33e-3 S/m now. The example exports a report and runs no simulation.
