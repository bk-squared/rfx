### Added — NTFF far-field model-tail witness (#PR)
- `NTFFWitness` records the projection of declared bins and directions on concrete fixed-length runs and judges each output's tail; projection stamps use the accumulator's DFT convention, including float64 runs near a null.
- A verdict is a conditional bound on the tail of the identified in-band model, assuming the structure is passive once the source is off: growing poles are clamped only when no channel's fit needs their growth (fit tolerance 1e-2), and refused otherwise.
- Content not identified, including above the identification band, is not covered, and full-bin convergence is not certified. S-parameter and ring-down growth judgements are unchanged.
- Only drives with an analytic end are admitted: `SinSquaredPulse` (zero after its duration) and `GaussianPulse` (a monotone bound on the pulse falls below 1e-16 of its peak, plus transit) before the identification windows; any other waveform or source family is refused. The memory bound and pencil parameter are read from `rfx.ringdown` when the run starts.
- Design export and `ntff_sweep` refuse an active `NTFFWitness` to prevent losing its selection or projection records.
