### Fixed — Reject failed signature property reads in memory certificates (#PR)

- A failed shape or weak_type property can no longer produce a valid certificate by looking absent. Both requested and compiled input signatures retain the failure reason. Genuinely optional attributes may still be omitted.
