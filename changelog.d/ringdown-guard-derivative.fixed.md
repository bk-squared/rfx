### Fixed — Gradients of `forward(ringdown=...)` include the modes at the decimation guard (#PR)

- When a ring-down window is long enough to be decimated, the poles beyond the
  guard of the decimated band are dropped from the result. They are now kept
  when the identified poles and the completed spectra are differentiated.
  Reported values and pole masks are unchanged, and so are gradients of a
  window that is not decimated. On one long record of a closed lossy cavity,
  d(1/Q)/dσ was 46.7 % too small before and now agrees with a finite
  difference (measured; record kept with the project).
- If the extra poles exceed capacity or make the derivative fit singular
  or non-finite, the derivative is NaN. The traced report names the cause
  and `gradient_witness` leaves the comparison unjudged.
