### Fixed — `write_touchstone` keeps close frequency samples apart (#PR)

- Frequencies were written with ten digits, and a float32 sweep was divided by the
  unit in float32. Samples 128 Hz apart at 2.1 GHz got the same label, and a delay read
  from them was wrong or undefined.
- A frequency that ten digits do not hold exactly is now written with seventeen, for
  all units and both file versions. The file of a float64 sweep whose labels fit in ten digits does not change.
