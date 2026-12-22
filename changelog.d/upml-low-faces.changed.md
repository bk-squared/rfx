### Changed — the documents say that `boundary="upml"` returns up to 38 % of the wave (#PR)

- With 12 layers the low faces return 18 to 23 % of a normally incident wave (eps_r 1 to 4) and the high faces 17 % of one at 45 degrees, on every mesh; `boundary="cpml"` returns 0.01 % or less.
  The support matrix used to say only that no reflection was measured. The absorber itself is unchanged; its fix is tracked in #3671.
