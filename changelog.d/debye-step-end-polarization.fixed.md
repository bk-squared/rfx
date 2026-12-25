### Fixed — absorbers and sources that touch a Debye material (#PR)

- A Debye material (water, tissue, a board with a relaxation pole) did not store
  the polarization of whatever is added to E after the curl: the absorber's
  correction, a source, a lumped element. An inductor or a series element in such a
  material is now solved with the edge's whole coefficient.
- **Absorber.** 16 layers in contact with water reflected -8 to -28 dB between 0.5
  and 2 GHz. They now reflect less than -60 dB, as in a plain dielectric.
- **Source.** A current source inside water left 39, 45 and 55 % of its charge on
  1, 0.75 and 0.5 mm cells, and the field in the body was as much too weak. It now
  leaves all of it.
- A lumped port inside water, and Lorentz and Drude materials, were not affected.
