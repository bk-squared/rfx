### Fixed — Preserve existing checkpoints on failed saves (#PR)

- Saving state, snapshots or materials now replaces the destination only after the complete HDF5 file closes. A failed write leaves the previous file intact or a new path absent.
