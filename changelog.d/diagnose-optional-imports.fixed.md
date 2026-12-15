### Fixed — `rfx-diagnose` distinguishes broken optional imports from missing packages (#PR)

- A missing dependency or another import error now produces a warning with the
  cause. Only a missing optional package gets the installation hint.
  Optional failures still leave the exit code unchanged.
