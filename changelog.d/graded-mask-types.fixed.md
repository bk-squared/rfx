### Fixed — Graded grids in geometry mask annotations

Type checkers now accept both `Grid` and `NonUniformGrid` when calling
`mask` on `Cylinder`, `Sphere` and `PolylineWire`. Mask values are unchanged.
