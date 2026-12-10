### Fixed — graded grids keep declared PEC and PMC faces (#PR)

Graded grids now retain declared PEC and PMC faces and boundary depths. PMC
walls are respected by film admission, flux monitors, wall masks, and graded
single- and multi-device boundary setup. Inconsistent face declarations are
refused instead of silently selecting conflicting boundary models.
