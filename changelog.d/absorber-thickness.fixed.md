### Fixed — mesh plans report the absorber thickness on each face (#PR)

- A graded end cell of 0.5 mm with 16 layers now reports 8 mm, even at
  a nominal spacing of 1 mm. Read `physical_thickness_by_face` for each
  side in metres. Disabled faces report zero. The numeric axis summary
  gives the thinnest active side or zero if both are disabled.
