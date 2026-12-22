### Fixed — A Kerr material is solved to its cubic's root at every field strength (#PR)

- Each step recovers E from D = ε0(ε_r + χ³|E|²)E. Four fixed-point passes
  did this before; they converge slowly as χ³|E|²/ε_r nears 1 and not at all
  beyond it. At χ³A² = 0.5 the phase shift of a continuous wave came out 1.58
  to 1.84 times the converged one, growing as the mesh was refined. At 0.3 the
  excess was 0.8 %, and at 0.2 it was 0.07 %.
- The root is now closed-form with two Newton steps, and its derivative is
  exact in `forward()`. `chi3=0` gives the same result as before.
- A negative `chi3` is stable only up to |E|² = (ε_r − 0.981)/(3|χ³|); this is
  now documented. Past it the field can grow to NaN, and the warning then names
  this cause; a run that ends sooner is finite and wrong.
