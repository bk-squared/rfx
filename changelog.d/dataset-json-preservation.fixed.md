### Fixed — Preserve dataset and JSON files on failed exports (#PR)

- Failed HDF5 and CSV dataset saves, geometry JSON exports and experiment reports now leave the previous file intact or a new destination absent. CSV compression still follows the requested filename.
