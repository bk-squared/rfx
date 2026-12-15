### Fixed — Fidelity reports distinguish missing bounds from a failed read (#PR)

- If a shape supplies the wrong number of corners, `fidelity_report()` now
  names the entity and reports the expected pair. A timeout while reading
  the bounds propagates. Shapes without bounds keep their existing finding.
