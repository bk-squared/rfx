### Added — Meshes with equal cells beside every sheet edge (#PR)

- `edge_aware_profile(normal_cell=...)` and `edge_aware_profiles(normal_cell=..., equal_normal_cells=True)` give every free sheet edge two equal cells on each side and place it by the edge rule, so a sheet is solved at its drawn size at any cell shape up to 3.8. `equal_normal_cells=True` also makes the cells above and below each sheet equal.
- Without these arguments every mesh is the same as before.
- `rfx.mesh_edges.edge_offset_rule(across, normal)` returns the offset in cells.
