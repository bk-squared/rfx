### Fixed — preserve requested precision across solver and analysis paths (#PR)

- Centralize field storage, coefficient and accumulator precision. Preserve float64
through UPML, oblique Bloch, distributed and experimental subgridded runs; enable
mixed storage on graded and distributed Yee lanes. Preserve float64 MSL and
topology inputs, and synthesize ringdown phase tables in host double precision.
Mixed oblique Bloch and mixed SBP-SAT subgridding retain explicit refusals;
the subgridding message explains the float16 coupling limit and supported precisions.
Keep the default float32 dtype resolver contract and remove the retired graded
precision warning from the live finding registry.
