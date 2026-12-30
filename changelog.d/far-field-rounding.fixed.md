### Fixed — correct far fields of large boxes that `NTFFWitness` refused for rounding (#PR)

- In single precision, one direction near a null of the pattern could turn the verdict of every direction at that
  frequency into `cannot judge: ntff:witness-reproduction`. The check adds the same samples in two orders and compares.
  Its limit followed the field, which is small near a null, while the rounding follows the terms that cancel there.
  The limit now follows those terms, and allows at most 0.1 % of the field.
- Two elements in a box of 3.4 wavelengths and a graded box of 4.4 wavelengths went from `cannot judge` in all
  directions to `witnessed` in all. Field values do not change, and neither do double-precision verdicts.
