### Fixed — PolylineWire bounds require three coordinates per point (#PR)

- `PolylineWire.bounding_box()` raises a `ValueError` naming `PolylineWire.points` for malformed point dimensions. Valid wires retain their two three-coordinate corners.
