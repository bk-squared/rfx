### Fixed — Touchstone layout comments must agree on port order (#PR)

- Automatic readers reject unknown or conflicting `rfx layout:` markers that
  could swap receiver and driven ports. An explicit layout still overrides them.
- The writer checks comment markers before opening the destination. Equivalent
  layout aliases keep their spelling in the file.
