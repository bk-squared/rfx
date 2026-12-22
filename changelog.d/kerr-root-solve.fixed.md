### Fixed — A Kerr material is solved to its cubic's root at every field strength (#PR)

- Each step recovers E from D = ε0(ε_r + χ³|E|²)E. The four fixed-point passes
  used before converge slowly as χ³|E|²/ε_r nears 1 and not beyond it: at
  χ³A² = 0.5 the phase shift of a continuous wave came out 1.58 to 1.84 times
  the converged one. At 0.3 the excess was 0.8 %, and at 0.2 it was 0.07 %.
- `forward()` differentiates the root exactly. `chi3=0` gives the same result.
- A negative `chi3` is stable inside the material up to
  |E|² = (ε_r − 0.981)/(3|χ³|), and up to less on a surface facing a lower
  permittivity. Past the limit the field can grow to NaN, which the warning now
  names, and a run that ends sooner can be finite and wrong.
