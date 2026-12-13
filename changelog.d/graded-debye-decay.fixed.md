### Fixed — graded Debye-only polarization uses the same precision on one and two CPUs (#PR)

- With JAX x64 enabled, splitting a float32 graded Debye box across two CPUs
  widened the polarization decay product. The probe difference reached
  6.75e-6 of the one-device peak over 300 steps. Both records now agree
  exactly on that case. Mixed Debye and Lorentz updates are unchanged. Float64 polarization keeps its precision.
