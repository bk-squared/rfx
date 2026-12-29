### Fixed — flux monitors with a window on a uniform mesh (#PR)

- **A flux monitor with `dft_window="hann"` or `"tukey"` weighs each sample at its own step on a uniform mesh.** The
  weight was taken one step late there and right on a graded mesh. For a pulse of some 200 steps in a record of 1200
  the uniform reading was 2.3 % high with `"hann"` and up to 0.6 % with `"tukey"` (up to 4 % in other models);
  a longer record did not remove it. Now equal cells give the same flux on both meshes. The default `"rect"` is not
  affected.
