### Fixed — a current-moment monitor refuses a wire port that leaves its slab, whichever end is declared (#PR)

- With the gap declared from its upper end (a negative `extent`) the check looked at one edge only. A slab that
  cut such a port ran and returned the pattern of the part inside.
- A port with `radius` also loads the edges one cell beside it. They must lie inside the slab too.
