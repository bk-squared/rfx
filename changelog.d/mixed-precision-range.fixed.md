### Fixed — A `precision="mixed"` run whose field passes the float16 range says so (#PR)

- The warning for non-finite values named the time step, conformal metal and
  metal in the absorber, but not float16's own limit of 65,504 V/m. It now
  names that limit first and says to lower the source amplitude or use
  `precision="float32"`.
- The support matrix and the simulation page state the limit, and that a field
  thousands of times weaker than the one near the source is lost in rounding.
