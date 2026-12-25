### Fixed — a source on the edge of a lumped inductor or series RLC drives the element (#PR)

- The element was solved before the source was added to its edge, so it did not see
  the source's current in that step. In the first step from rest it drew none: 0.054
  V/m instead of 0.008 V/m on a 2 mm edge with 15 ohm and 0.5 pF in series.
- With the source on the element and the receiver elsewhere the response differed
  from the one with both exchanged, by 34 % in one circuit, and the gradient in R had
  the wrong sign. Both directions now agree.
- A source one cell or more from the element gives the result it gave before, and so
  do a resistor or a capacitor alone.
