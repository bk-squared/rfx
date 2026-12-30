### Fixed — Identify the wall in boundary refusals (#PR)

- When a microstrip port starts at zero height and the lower wall is not
  metal, the conductor check now points to `boundary.spec.z.lo` if the
  design relies on that wall for the ground. The exported geometry is unchanged.
- A subgridded run now lists the declared magnetic wall faces in its
  refusal, so the caller can locate each unsupported boundary.
