### Changed — coaxial ports lay out their line from physical decay lengths on the realized grid, not fixed cell counts (#PR)

- The measurement planes start where the TE11 and TE21 evanescent modes from the feed have decayed to the port's
  `layout_tolerance` (default 1e-2), computed from the realized cell sizes; one rounding rule maps lengths to grid
  indices on uniform and graded meshes.
- Every calculator feed is shielded at the feed end, so the line seen by the extractor is closed.
- A frequency bin where the line's wave does not propagate is refused: its gamma and fit residual are NaN, and the
  calculators' keyword `layout_tolerance` must agree with the port declaration or the call is refused.
- Fill-only permittivity scaling ignores the shield cap’s PEC cells when checking uniformity;
  non-uniform dielectric fill is still refused.
- At or above 60% of `freq_max`, a port's `freq_min` now starts a default sweep through `freq_max`
  in both line calculators. Previously the 11 default bins could coincide or fall below the port band.
