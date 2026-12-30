### Fixed — one loss per wall, a patch in pieces, 2-D preflight (#PR)

- **Refused now:** a second `add_wall_loss` for a wall or solid that an earlier call named. The two metals counted as lying
  in parallel, so the same call twice doubled Q. Name each wall once.
- `edge_aware_profiles` meshes a patch drawn in several pieces like the whole one, also where a seam lies inside the width of the feed.
  A feed that ends partly at a seam and partly inside another piece still needs `normal_cell` or `equal_normal_cells`.
- Preflight no longer reports metal in a 2-D model as 50 % off the grid along z.
