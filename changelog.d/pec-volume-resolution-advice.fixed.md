### Fixed — the resolution advice for a metal block no longer depends on where the block stands (#PR)

- `preflight()` warns with the code `mesh_resolution` when a metal volume is 3 to under 5 cells thick. It compared the
  count of cells without a tolerance, so the rounding of the drawn corners decided at exactly 3 and 5 cells. On 1 mm
  cells a block 5 cells thick was warned at 5 of 13 places and one 3 cells thick at 9 of 13.
- A block of 5 cells is now never warned and one of 3 cells always. No solved number changes.
