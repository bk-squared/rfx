### Added — Lumped and wire S-matrix scans include conductor loss on one device (#PR)

- Uniform and graded scans now accept `add_wall_loss(...)` on PEC solids and faces.
  The surface resistance stays fixed at `f0`. The `wall_loss_band_centre_rs`
  diagnostic gives its ratio to the frequency-dependent value at both band edges.
- In a PEC-slab cavity the unloaded Q from wire-port S11 is within 0.2% of the
  closed form on three meshes. Scans with `devices=` still refuse wall loss.
