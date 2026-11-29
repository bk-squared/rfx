### Fixed — bound short tails of unresolved decaying poles (#PR)

- Settling checks, ring-down early stops, the `growing_poles` entry of the
  `run(ringdown=)` report and the probe-channel check now bound short tails of
  unresolved decaying poles. Their judged shares increase by 2/(1 + exp(2H Re(s) dt)),
  up to a factor below 4/3 when the resolution band condition holds; shares
  over 1e-2 are refused. Growing-pole shares are unchanged.
