### Fixed — far fields that `NTFFWitness` refused in every direction because one direction was almost zero (#PR)

- The check adds the same samples in two orders and compares. In single precision one direction near a null of the pattern,
  such as a pole of the angular grid, could turn the verdict of the whole frequency into
  `cannot judge: ntff:witness-reproduction`. A difference that the rounding of the added terms explains now refuses only a
  direction of which it is more than 0.1 %. A larger one still refuses the frequency, which can also happen to a correct run
  at frequencies where the pulse is weak.
- Two elements in a box of 3.4 wavelengths and a graded box of 4.4 wavelengths went from `cannot judge` in all
  directions to `witnessed` in all. Field values do not change, and neither do double-precision verdicts.
