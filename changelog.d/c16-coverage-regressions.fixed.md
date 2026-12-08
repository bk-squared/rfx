### Fixed — every sheet conductor covers a tangential edge only when the whole edge lies inside its drawn outline (#PR)

- Cylinder, imported-mesh and custom sheets now follow the rule Box sheets already followed; two sheets drawn 0.6 mm apart on 1 mm cells stay two conductors, and point sampling no longer adds or drops edges.
- Volumes keep the cell-centre rule. Where a volume and a sheet with the same outline end on different edges (one cell at each end for an off-grid outline), preflight, run() and forward() report `volume_sheet_edge_mismatch`.
- Non-Box sheets get the same area-based size verdict as Box sheets.
- Empty traced sheets are refused, and imported mesh areas keep holes and overlaps without an extra dependency.
