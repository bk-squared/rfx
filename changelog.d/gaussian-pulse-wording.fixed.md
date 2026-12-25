### Fixed — `GaussianPulse` is documented by its real spectrum, which peaks below `f0` (#PR)

- `f0` and `bandwidth` only set the pulse width. The spectrum peaks at `f0 * bandwidth / √2`: 0.35 `f0` at the default bandwidth of 0.5, where `f0` itself is 21 dB below the peak. The docstrings and pages called `f0` the centre frequency (#3573).
- To drive a band centred on one frequency, use `ModulatedGaussian`. No pulse, default or result changes.
- `angle_deg` of the oblique plane wave: a positive angle tilts toward the negative transverse axis for `direction="-x"`.
