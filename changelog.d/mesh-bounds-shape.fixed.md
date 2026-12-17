### Fixed — Mesh bounds require two three-coordinate corners (#PR)

- `MeshShape.bounding_box()` now raises `ValueError` naming `MeshShape.bounds`
  for malformed corner dimensions. Previously a two- or four-coordinate
  corner could reach a mask reader before failing. Valid bounds are unchanged.
