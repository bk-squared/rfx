### Added — lumped-port terminal contact and discrete load readback (#PR)

- `Simulation.port_terminal_readback()` reads one-cell lumped-port PEC contacts,
  connectivity and discrete loads before any time steps.
- Preflight warns with `lumped.terminal_missing_contact` when a terminal lacks
  PEC contact and `lumped.terminal_contact_unavailable` when the check cannot
  establish contact. Both warnings are advisory.
