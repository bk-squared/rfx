### Fixed — S between waveguide modes that differ (#PR)

- **With the default `normalize=False`, S between two modes of different cutoff or type is a power-wave ratio.** The
  factor √(Z_j / Z_i) was applied between unlike media only. It was missing between two modes of one port
  (`n_modes` above 1) and between guides of different width: a lossless block that couples TE10 and TE20 gave column
  powers of 1.54 and 0.74, now 1.000; a step from a 22.86 mm to a 17.78 mm guide gave S21/S12 of 1.56 at
  9.5 GHz and 1.14 at 12.8 GHz where the two are equal, now they agree within 1 % on a step from 24 to 18 mm.
  Reflections and S between equal modes do not change. 2.3.1 has the error; there sqrt(|S21·S12|) is the magnitude of
  both on a reciprocal structure.
