### Fixed — eleven small repairs of ports, modes, objectives, reports and written files (#PR)

- Mesh plans report the absorber thickness that is built on each face, `physical_thickness_by_face`; a graded end cell read the nominal spacing.
- `ConvergenceResult` shows no extrapolated value when the three finest meshes show no trend, and gives the reason; `diagnostics` holds how the order was chosen.
- A write that fails partway keeps the earlier Touchstone file, surrogate data, artifact report, scene, raw microstrip record or `rfx plot` figure.
- `solve_waveguide_modes` names each mode of a filled guide by its own eigenvalue; TE21 and TM21 of a filled WR-90 both came back as (3,0).
- A current-moment monitor refuses a wire port that leaves its slab also when the gap is declared from its upper end or has a `radius`.
- Objectives keep host frequency precision even with JAX x64 off. A query 100 Hz above 5 GHz could select 4 GHz over 6 GHz. They ignore NaN outside the band, reject invalid indices and square float16 probes in float32. Drive scale leaves energy ratios unchanged. At a drive of 1e-20, `minimize_reflected_energy` gave 0 for a ratio of 0.25. Check for NaN from `maximize_bandwidth` on an empty band, `steer_probe_array` on an empty, silent or nonfinite suppression window, or `minimize_reflected_energy` on such an incident window.
- `add_polarized_source` drops only a weight below 1e-15 of the pair; before, one at 1e-10 vanished without a message.
- A resistive sheet on a board's surface reads the edge's own permittivity: on εr 4.4 with 377 ohm the frequency of no reflection was 6.3, 3.2 and 1.6 % off on 6, 12 and 24 cells.
- With raw arrays, `make_source(amplitude_kind="current")`, `make_j_source` (default or current) and `make_port_source` read both sides of a periodic cut. Between permittivities 1 and 9 the drive was 5 times too strong.
- `gradient_record_length_witness` with `floor_frac=0` lists a response that vanishes in the longer record as infinite, not as 0.
- `preflight()` compares the 3 and 5 cells of its advice on a metal volume (`mesh_resolution`) with a tolerance. On 1 mm cells a block of 5 cells was warned at 5 of 13 places and one of 3 cells at 9 of 13; now none and all. No solved number changes.
