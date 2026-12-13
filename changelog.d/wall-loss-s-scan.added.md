### Added — Lumped and wire S-matrix scans include conductor loss on one device (#PR)

- Uniform and graded per-drive scans now accept `add_wall_loss(...)` on PEC
  solids and faces, including multi-port runs. A single wire port on a uniform
  mesh already used the main record. Scans with `devices=` still refuse wall loss.
- Surface resistance stays fixed at `f0`. For concrete positive frequencies and
  fixed `f0`, `wall_loss_band_centre_rs` reports the ratio to the conductor's
  frequency-dependent resistance at both ends of the read band.
