### Fixed — Waveguide calculator keeps informational preflight items out of warnings (#PR)

- Uniform and graded waveguide setup use the report's warning policy, including unknown severities.
- On the measured WR-90 thru at one step, mirror-scene warnings fall from 5 to 4;
  near-cutoff-scene warnings fall from 8 to 5 (informational warnings: 1 to 0 and 3 to 0).
- Each info item now appears once on stdout as `  [PREFLIGHT] <item>`;
  `preflight_sparameters(calculator="waveguide")` still retains it in `.infos`.
