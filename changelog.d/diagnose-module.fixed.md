### Fixed — Run installation diagnostics without JAX (#PR)

- Use `python -m _rfx_diagnose` or `rfx-diagnose` to check an installation.
  Both commands report a missing or unsupported JAX and exit with status 1
  without a traceback.
- The documentation scan now fails if grep cannot read a scan target.
