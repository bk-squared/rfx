### Fixed — Compensate the local spectra used by the reciprocity adjoint (#PR)

- `gradient="adjoint"` now retains small late contributions to E and curl(H) in the design region.
  On a synthetic 146,000-step CPU record, the largest summation error fell from 4.55e-5 to 4.65e-8
  of the component peak against a complex128 sum of identical terms. With float64 phase as the reference,
  the compensated spectrum still differed by 8.66e-5 of peak because the local phase uses float32.
