### Fixed — capacitors, resistors and lossy material on edges smoothed with `"full_tensor"` stay passive (#PR)

- An edge passed its neighbours the whole current that enters it, also the part that its
  capacitor or resistor takes. A few capacitors at a dielectric surface could make the
  field grow without a source, and a resistor there could feed a cavity slowly.
- It now passes only the current that displaces its own dielectric, and less of it where one
  step takes more than the edge's own field, at a conductivity above 2 eps / dt. Lossless
  models without lumped loads on such edges keep their results.
