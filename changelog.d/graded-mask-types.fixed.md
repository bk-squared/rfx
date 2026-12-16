### Fixed — Graded grids in geometry mask annotations (#PR)

- Type checkers now accept both `Grid` and `NonUniformGrid` when calling
  `mask` on `Cylinder`, `Sphere` and `PolylineWire`. Mask values are unchanged.
- When inspecting these methods with `typing.get_type_hints`, pass
  `localns={"NonUniformGrid": rfx.NonUniformGrid}` to resolve the type-only import.
