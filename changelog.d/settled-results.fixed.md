### Fixed — settled results that were refused, saved guides with an open side, training archives (#PR)

- **An empty or matched waveguide with one mode per port passes the settling check again.** Its |S11| is the rounding of
  the records, about 1e-6. A wave that cancels to within 1.2e-4 of its records, with all that is missing, is now judged
  against those records: a WR-90 guide 100 periods long reads −121 dB, not −12 dB. A null above that is judged as before,
  and an empty guide with `n_modes=2` stays `undetermined` or `fail`. 2.3.1 is not affected.
- `NTFFWitness` accepts more settled far fields: its bound on the missing tail was three times too large. On a lossless
  cube of permittivity 38, 10 of 21 frequencies pass instead of 2, each within 0.03 dB of a record four times longer.
- A saved full-aperture guide refuses a declared open side wall by name after import. A uniform guide could run with that
  wall replaced by PEC. Older files, without `boundary.faces_declared`, keep their defaults.
- `export_training_data` writes `dt` in seconds, one per sample. Older archives lack this key.
- A refusal names the wall it means: `boundary.spec.z.lo` under a microstrip port, magnetic faces with subgridding.
