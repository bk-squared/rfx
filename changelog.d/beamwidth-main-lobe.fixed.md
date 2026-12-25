### Fixed — `half_power_beamwidth()` measures the main lobe in the plane you name (#PR)

- A beam along z, such as a patch antenna's, gave half its width: 45 degrees for a
  cos² pattern whose width is 90. The cut now joins both halves of the plane.
  Sample phi = 0 and pi for `"E"`, pi/2 and 3 pi/2 for `"H"`. With only one half
  sampled such a beam returns `nan`.
- Side lobes and grating lobes no longer count: two dipoles 1.5 wavelengths apart
  gave 88.6 degrees for a main lobe of 18.8.
- `"E"` read the first azimuth in `phi`, whatever its angle. It now reads phi = 0,
  and a plane that was not sampled within 1 degree is refused.
- A cut without a half-power point on both sides returns `nan`, as documented.
  A flat cut returned 180.
