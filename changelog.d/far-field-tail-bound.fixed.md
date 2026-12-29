### Fixed — the far-field record-end check no longer refuses settled results because its bound was three times too large (#PR)

- `NTFFWitness` bounds what each decaying mode would still add after the record. Between the mode's frequency and the
  requested one the bound carried a factor of 3 that a single decaying mode never needs; the factor is now 1, for every
  decay rate and every length of the continuation. It bounds everything that may follow, so it can be far above what a
  few more steps add.
- On a lossless cube of permittivity 38 (10 mm, 21 frequencies from 3 to 7 GHz, 16000 steps) 10 frequencies are now
  accepted instead of 2, and each lies within 0.03 dB of a record four times longer. The other 11 are still refused,
  most of them near the cube's own resonances, where the longer record moves the value by up to 5 dB. The far field
  itself does not change, only the verdict.
- The check is also faster: on that cube, judging one frequency at 16000 steps takes 0.6 s instead of 3.5 s. It factors
  the fit once instead of once for every growing mode it tries; accepted and refused frequencies are the same.
