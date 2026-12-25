### Fixed — `read_touchstone` keeps to three rules of the Touchstone standard (#PR)

- The noise block of a version 1.0 two-port file was read as S-parameters whenever it had
  a multiple of nine lines, and refused otherwise. It is now left out of the result.
- Only the first option line counts. A later one changed the unit, format and reference of
  the whole file.
- A `[Reference]` list may continue on the next lines after its first values. Such files
  were refused.
