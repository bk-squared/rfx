### Fixed — Grid now declares its six per-face padding depths for type checkers (#PR)

- The lower and upper pad counts on each axis are integers. They still come from the realized boundary depths, with no new default values.
