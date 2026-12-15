### Changed — Coax calculators share the settling channel order (#PR)

- Reflection, two-port and microstrip transition calculations use the same
  ordering of voltage records and field probes. A probe alone still cannot
  establish settling when no voltage record is present.
