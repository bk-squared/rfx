### Fixed — Preserve NTFF surface and port V/I files on failed NPZ writes (#PR)

- Both replay writers now replace the requested file only after the archive closes successfully. Failed saves preserve an older file or leave a new path absent, including when NumPy adds the .npz extension.
