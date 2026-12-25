### Fixed — ten small repairs of ports, modes, objectives, reports and written files (#PR)

- Mesh plans report the absorber thickness that is built on each face, `physical_thickness_by_face`; a graded end cell read the nominal spacing.
- `ConvergenceResult` shows no extrapolated value when the three finest meshes show no trend, and gives the reason; `diagnostics` holds how the order was chosen.
- A write that fails partway keeps the earlier Touchstone file, surrogate data, artifact report, scene, raw microstrip record or `rfx plot` figure.
- `solve_waveguide_modes` names each mode of a filled guide by its own eigenvalue; TE21 and TM21 of a filled WR-90 both came back as (3,0).
- A current-moment monitor refuses a wire port that leaves its slab also when the gap is declared from its upper end or has a `radius`.
- Objectives select the requested samples with JAX x64 on, ignore NaN outside the band, reject indices out of range and square float16 probes in float32; `steer_probe_array` keeps the power ratio under a common drive scale.
- `add_polarized_source` drops only a weight below 1e-15 of the pair; before, one at 1e-10 vanished without a message.
- A resistive sheet on a board's surface reads the edge's own permittivity: on εr 4.4 with 377 ohm the frequency of no reflection was 6.3, 3.2 and 1.6 % off on 6, 12 and 24 cells.
- `make_source`, `make_j_source` and `make_port_source` on the cut of a periodic axis read the cells on both sides; between permittivities 1 and 9 the drive was 5 times too strong.
- `gradient_record_length_witness` with `floor_frac=0` lists a response that vanishes in the longer record as infinite, not as 0.
