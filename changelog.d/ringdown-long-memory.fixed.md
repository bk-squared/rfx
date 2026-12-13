### Fixed — Deferred ring-down reports retain long-window memory refusals (#PR)

- The traced witness in both probe and port reports names the long window
  and the original stage (1 for the pencil, 2 for the residue fit), even
  after the memory limit changes or the source overlaps that window.
  The main completion and the choice between WE and W2 stay unchanged.
  A refused long fit still cannot support a gradient comparison.
