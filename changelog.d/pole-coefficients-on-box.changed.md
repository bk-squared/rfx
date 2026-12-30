### Changed — Per-pole coefficients of dispersive materials are held on the material's box (#PR)

- Debye, Lorentz and Drude pole coefficients and their edge averages are held only on the box that covers the dispersive cells, with and without `subpixel_smoothing=True`, on uniform and graded meshes and across several devices. They were held on the whole grid.
- In a gradient with respect to the cell widths with 10 Debye poles in a box of about a tenth of the grid, about 85 values per cell are kept instead of 359. One more Debye pole adds 0.08 instead of 16 to 22 where the material fills 0.5 % of the grid, and 0.6 to 0.95 instead of 19 to 35 where it fills 1.6 %. A dispersive material that fills the grid keeps what it kept before.
- Fields are identical in all compared scenes, and gradients agree within 3e-7 of their largest value. The strength of a pole map that touches a high wall can differ in the last digit.
- A direct call of `init_debye` or `init_lorentz` still returns whole-grid arrays, with the same values as before.
