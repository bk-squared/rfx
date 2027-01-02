# rfx Support Matrix

> **Using an installed release?** This page is for the current `main`: read the
> [support matrix of 2.3.2](https://github.com/bk-squared/rfx/blob/docs/v2.3.x/docs/guides/support_matrix.md).

This page describes what can be used now. It does not treat a passing unit test
as RF validation, and it does not infer support for one combination from support
for another.

Known defects that a user can hit inside these limits are listed separately in
[known limitations](known_limitations.md); this page states what is supported,
that one states what is currently wrong.

Status terms:

- **supported** — documented for routine use within the stated limits
- **limited** — documented only for the exact geometry, mode, mesh, or observable
  restrictions listed here
- **experimental** — the code path runs and has regression coverage, but the RF
  evidence is not sufficient for a documented result
- **not documented** — code may exist, but there is no current public workflow
- **unsupported** — the requested combination raises an error

Accuracy and evidence statements inside a row carry one more word:

- **validated** — a committed test or frozen fixture in this repository judges it
  against a closed form or a reference; the file is named beside it
- **diagnostic** — reported, not judged (a check, or a fitted quantity that does
  not enter the result)
- **provisional** — measured, but on one mesh or before a change that is still moving
- **planned** — not implemented
- **refused** — the code raises before the first time step; the
  [Refused inputs](#refused-inputs) table names the message's remedy and the test
  that pins it

The refused-input rows below state what the code refuses now; a "Pending for 2.0 — tracker N"
note on a row names the tracker for that refusal.

## Current documented baseline

The general baseline is a uniform Cartesian Yee grid with `pec` or `cpml` faces
where the selected feature is listed as supported. For open domains use
`cpml`. Its normal-incidence reflection limits are **provisional**.
On one uniform 1 mm vacuum grid, a TEM pulse tests both x faces at 2, 10
and 30 GHz. With κₘₐₓ = 1 the test requires reflection magnitude to fall
as depth increases from 4 to 8 to 16 cells. Subtracting a longer-domain
run isolates the echo. Accuracy against the discrete PML reflection curve
across mesh refinements remains unverified
(`tests/unit/boundaries/test_cpml_reflection_coefficient.py`).
`"upml"` is another name for `"cpml"` and builds the same absorber. With 12 layers each
of the six faces returns less than 0.02 % of a wave at normal incidence and at 45 degrees
on 1, 0.5 and 0.25 mm cells (`tests/oracle/test_upml_face_reflection.py`, one frequency,
7.07 GHz).
Documented sources
include point/current sources and the port families listed under
[S-parameters](#s-parameters).
Documented observables include time-series probes, flux monitors, resonances from the matrix pencil fit, benchmarked NTFF cases, and the explicitly listed port results.

| Feature | Status | Current limits |
|---|---|---|
| Uniform Cartesian Yee workflows | **supported** | Primary documented grid; each source and observable still has its own restrictions. |
| Constant loss tangent over a band (`constant_loss_tangent`) | **provisional** | Debye poles with `eps_inf` at least 1, whose loss tangent stays within 1 % and eps' within 0.5 % of the causal constant-Q model at 1601 frequencies across the stated band, apart from the 400 it is fitted on; the call refuses otherwise, and refuses a traced argument (`tests/unit/materials/test_constant_loss_tangent.py`). A PEC cavity filled with it rings at the constant-Q model's exact complex root, frequency within 1 % and Q within 2 % at its four modes in the band on three meshes and over three record lengths, where a constant `sigma` rings at its own root with Q ∝ f (`tests/oracle/test_constant_loss_tangent_cavity.py`, slow_physics). Not yet checked against a published laminate result. Library materials keep their single-frequency `sigma`. Use `subpixel_smoothing=True` for off-grid laminate faces with the fitted poles. |
| Spatial Drude/Lorentz pole maps | **experimental** | `LorentzPoleMap` (including `RelativeStrength`), `drude_pole_map` and `lorentz_pole_map` sample strength and damping at physical cell centres on uniform and graded meshes. Use `Simulation(dx=...)` or `auto_configure(dx_override=...)` and check local phase resolution. A spatial map has no scalar band bound. A map with one value everywhere gives the scalar pole's fields bit for bit, and zero-strength cells carry no polarization (`tests/unit/materials/test_pole_map_runs.py`). The float64 spectral pins run on uniform and graded meshes (`tests/unit/materials/test_pole_map_runs.py::test_p2_staircase`); a float64 run builds the edge fractions in float64. Gradients pass a 1.5x-longer-record witness (`test_p7_record_witness`, slow, run by hand on a 64 GiB CPU node at each release). Aligned vector padding supports mixed Debye and Lorentz or Drude poles with spatially varying damping. A reverse-mode gradient through a map whose damping is one value over its cells uses the scalar pole's memory; a map whose damping varies uses about 3x. Coefficient witnesses are in `tests/unit/materials/test_pole_map_coefficients.py`. `distributed_v2`, `distributed_nu`, subgridded execution, design export, scalar material fitting, grid-less realization and unjudged tuple a/b prebuilt coefficients are refused. |
| Precision modes | **limited by observable** | `precision="float32"` is the default. The electric update stores small conductivity losses separately, including in Debye, Lorentz and Drude media. A decrement below the field's rounding resolution can still vanish. With zero curl, zero pole strength, εr = 1 and σ Δt / ε₀ = 1e-8, the Debye and Lorentz updates leave a unit float32 field at 1 after 100,000 steps. The centered recurrence in higher precision gives 0.99900050. Debye relaxation can also change the last digits. `"float64"` runs on one device, on a uniform or a graded Yee mesh (on a graded mesh: `run()`, `forward()`, `compute_waveguide_s_matrix(...)` and wire/lumped S). It is **refused** on multi-device and subgridded runs, with an oblique Bloch TF/SF source, and unless JAX 64-bit mode is on in the process. It widens the fields, the time records, the DFT accumulators, the E/H step coefficients, the CPML auxiliary fields (psi) and the CPML curl coefficients formed from dt, and the pole (ADE) coefficients. The model is built in float64 too: the material arrays (eps, sigma, mu, Kerr chi3), the pole edge weights, the conformal-PEC edge fractions, the graded mesh's cell widths and metrics, the CPML profiles, the source tables, the TF/SF profiles and corrections, the smoothing operands and the waveguide reference materials; `tests/contracts/test_float64_model_invariant.py` finds no float32 array left in a float64 model. The DFT frequency bins stay float32. Ring-down completion in float32, on one PEC box of 60 × 50 × 40 mm with 2 mm cells, a 16 mm slot in one wall and a weakly lossy fill, read at eight E probes from 3 to 7 GHz: the completed spectrum differs from the float64 run by 1.5e-4 to 1.7e-4 of each probe's peak with a 0.5 µs record, 4.3e-5 to 8.4e-5 at 2 µs and 5.4e-6 to 7.1e-5 at 8 µs. Where the spectrum is within 20 dB of its peak, the difference is at most 0.0019 dB and 0.030° at 0.5 µs, 0.0042 dB and 0.028° at 2 µs and 0.00062 dB and 0.0041° at 8 µs. The derivatives of the identified poles s with respect to a permittivity parameter p (ds/dp, the pole tangents) are off in float32 by 7 % to 11 % of their in-band peak (measured; record kept with the project). On one material-free CPML box with uniformly spaced cells, graded float64 equals uniform float64 exactly at 12 and 36 steps (`tests/contracts/path_equivalence/test_float64_exact.py`); with a Debye and Drude block the two differ by one float64 rounding unit (measured; record kept with the project). On one lossy Drude-filled PEC box rung for 30 ns, a pole fit of the graded float32 record finds 33 and 21 poles in its two windows beyond the 12 physical ones, and of the graded float64 record none (measured; record kept with the project). `"mixed"` is uniform-single-device only; with CPML its float16 field storage raises the absorber residual floor, so it is not a substitute for float32 near low-reflection or S-parameter floors. It holds a field only up to 65,504 V/m: a point source in small cells can pass that, and the run then returns non-finite values and warns. Below that limit float16 rounds each stored field to about 5e-4 of its value: in one closed metal box with 0.1 mm cells, the field 2 mm from a point source, 4e-6 of the source cell's peak, was wrong by 3e-4 of that peak (measured; record kept with the project). **diagnostic** — in one closed lossless cavity the float32 error grew with the record length; with CPML walls it did not. In that cavity (20 mm across, PEC walls, a dielectric block inside), the float32 error of a point probe's DFT value and of its forward-mode derivative with respect to the block's permittivity (each relative to the largest float64 value over the 16, 20 and 24 GHz bins; the larger of the two, over record lengths from half to all of the steps) is 2.5×10⁻⁵ at 1 000 steps and 6.6×10⁻⁵ at 4 000 steps; with CPML walls around the same cavity it is 8.5×10⁻⁷ and 8.3×10⁻⁷ (`tests/unit/autodiff/test_float32_gradient_record_growth.py`). Use `precision="float64"` when the derivative of a resonant response in a closed lossless structure with a long record must be accurate to better than these values. |
| Diagonal cell materials in `forward()` | **limited** | On one uniform or graded Yee mesh, `eps_override` and `sigma_override` independently accept `rfx.CellComponents(x, y, z)`. Each traced or concrete array has `grid.shape`. Each edge takes its own component's area-weighted cell mean. Lumped loads, wire corrections and films remain edge-owned. CPML and dispersive poles use the realized components. Refused on multiple devices, with subgrids, smoothing, conformal PEC, design boxes, Kottke occupancy, dual-average interfaces, Kerr, surface impedance, wall loss, current moments, TF/SF or Floquet excitation, coaxial, waveguide or microstrip ports, and in the waveguide and microstrip S-matrix calculators. Use a scalar cell array where supported. The design-box conductivity tuple still supplies edge values directly. See `tests/contracts/test_cell_components.py` and `tests/oracle/test_component_cavity.py`. |
| Rectangular-waveguide incident tables | **limited** | Uniform and graded ports accept a static `incident_table_tol` in (0, 1e-5]. Explicit values remove the sampled DC area and bound the peak E correction by exp(−12.5). Omission preserves the original pulse. The H tail and change use the declared fraction of peak H, the discarded half twice that fraction. Unmet bounds at FFT length 2²⁴ are refused. This controls source truncation only. |
| Rectangular-waveguide S-matrix | **limited** | Use `compute_waveguide_s_matrix(...)`. With one driven waveguide port and the others at amplitude 0.0, `run()` and `forward()` return each port's `s_driven`, the S column of the driven port. For a dielectric step the recorded mesh series covers `run()` only. The current test checks both entry points on one uniform and one graded mesh. See [Rectangular-waveguide port](#rectangular-waveguide-port) for the magnitude, phase and gradient limits. A full-aperture port needs PEC on its transverse faces: on a uniform mesh an omitted boundary is solved as PEC with a warning, and a declared absorbing or other non-PEC transverse face is **refused**; on a graded mesh an omitted boundary is **refused** (declare e.g. `boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}` for an x-directed guide). A waveguide port with any PMC face and `eps_override` together with `subpixel_smoothing` are **refused**. Uniform `precision="float64"` (with JAX x64 enabled) and `precision="mixed"` honor the requested field storage, independently of accumulator and result dtype; a graded mesh accepts `"float32"` and `"float64"`. Differentiation through `eps_override` / `sigma_override` runs on `normalize=False` and `normalize="flux"` only; `normalize=True` is host-assembled and raises `NotImplementedError` for a traced override. A traced override may cover the ports of single-mode guides: the first derivative follows every cell of a port section, see [Differentiating a waveguide port section](known_limitations.md#differentiating-a-waveguide-port-section). Multimode (`n_modes>1`) is host-assembled and outside the differentiable chain. Each port splits its waves with its own medium's discrete modal impedance. The wave amplitudes include the correction for averaging the two magnetic planes. The squared magnitude of each amplitude divided by its modal impedance gives the wave power. For ports in different media (an empty port facing a wall-to-wall filled one), `normalize=False` returns the power-wave ratio `(b_i / a_j)·√(Z_j / Z_i)`, and `normalize=True` and `"flux"` refuse unequal media. The `normalize="flux"` result dtype follows `JAX_ENABLE_X64` (complex64 by default, complex128 under x64), as `normalize=False` does. **validated** — the WR-90 chain battery (thru, PEC short, `eps_r = 4` slab against the analytic Airy result) is gated by `tests/oracle/test_waveguide_chain_battery_v18_close.py` against the live fixtures `tests/fixtures/waveguide_chain_battery/fixture_931_realized_pec_forward2_run369367259427.json` and `fixture_live_cells_20261226.json`; read the numbers there. The older fixtures in that directory are kept for history and are not current evidence (`tests/fixtures/waveguide_chain_battery/README.md`). Fences: junctions and multimode are excluded; graded meshes are validated for the battery's DUTs in their own row. **diagnostic** — the power a lossless WR-90 guide returns on `normalize=False`: over 8.2-12.4 GHz with 18, 36 and 54 cells across the broad wall (λ/19, λ/38 and λ/57 at 12.4 GHz), Σ_r |S_rj|² stays within 2.5e-5 of 1, above and below, for an empty guide and with a PEC sphere of 2.5 mm radius inside; with 9 cells the empty guide exceeds 1 by up to 4.1e-4 (measured; record kept with the project). **Historical diagnostic** — on a matched or empty guide, where the exact S11 is 0, the previous two-port extraction read a floor |S11| that fell as the square of the cell: 2.8e-3, 7.3e-4 and 1.9e-4 of the incident amplitude (−51, −63 and −75 dB) with 27, 54 and 108 cells across a 40 × 21 mm guide (5.8–6.4 GHz, observed order 1.95 and 1.97). About half of it was tan²(βh/4), from the port's two-plane average of H against its single-plane impedance. Its last part, about 2 % of the floor, settled slowly with record length and was attributed to the port (measured; record kept with the project). On a WR-90 guide uniformly filled with `eps_r = 2.2` (5.0–7.9 GHz) the band maximum of the floor was 2.46e-3, 1.20e-3 and 7.24e-4 with 30, 45 and 60 cells across the broad wall (observed order 1.77 and 1.76). The tests hold the 27-cell floor of the 40 × 21 mm guide and the 45-cell floor of the filled WR-90 guide to the value above plus 2 dB (3.52e-3 and 1.51e-3), and hold empty WR-90 guides at 45 cells to the same 1.51e-3: a regression bound, not an accuracy statement for S11. Those historical floors include the effect of averaging H across two planes. The wave split now corrects that average using the actual distances to both planes. For a pure forward wave of the same mode in the same medium on equal pitches, the correction cancels in S21. A reflected wave or unequal pitches can change S21. Recheck small reflections against mesh and record length. |
| Microstrip-line S-matrix | **limited** | Use `compute_msl_s_matrix(...)` with the laplace/quasi-TEM model, within the limits of each measurement below. Raw extracted S is the default (`enforce_passivity=False`) and is the value differentiated. Passivity projection is opt-in on the concrete measurement channel and is skipped for `eps_override`. Under `eps_override`, S is moved from the probes to the feed planes along the line the override sets under each port (its beta and Z0, and the gradient carries that term); an override that varies under a port line between its feed plane and its first probe, and a call under `jax.jit`, are **refused** (see [known limitations](known_limitations.md)). Automatic probe offsets and spacing are recounted using the feed-line cells on the grid; a ladder crossing a grading ramp retains the old counts with a warning, and the routing checks retain their ramp refusals. `add_msl_port` accepts `+x`, `-x`, `+y`, and `-y`; experimental `mode="eigenmode"` supports these directions on one device. With Laplace or uniform feed a signal strip drawn behind a line port is an open stub; it is **refused** when an odd quarter-wave resonance of its effective length lies within a factor of 1.5 of the band read, and only reported by preflight otherwise. S uses positive real per-port power-wave references: each port's declared `impedance=` (default 50 Ω), exposed as `reference_impedances`. On supported feeds `wave_reader="mode_overlap"` adds four transverse DFT planes per drive and a sparse host solve of each distinct port section, `compute_msl_s_matrix` on one device or several and `compute_mixed_s_matrix` on one device (it refuses `devices=`). The waves use the solved `modal_line_impedances` and `line_gammas` before conversion to the declared reference. Unsupported sections and V/I replay use `voltage_current` with a `wave_reader_reason`. The analytic `line_impedances` and `shift_beta` describe V/I transport. The fitted Z0 stays diagnostic. There the waves are formed at the line Z0, reported as `line_impedances`; the fitted Z0 enters neither. See the [MSL power and replay contract](msl_power_contract.md). The openEMS notch comparison uses a 254 µm substrate. It does not cover the 300 µm chain battery or the uniform thru line. The extractor also reports a fitted `beta`; it is **diagnostic** and does not enter S (`tests/unit/sparams/test_msl_fitted_beta_does_not_enter_s.py`). **validated** — the fit recovers a known `beta` to 0.05 % on synthetic data that is exactly the fitted model (`tests/unit/sparams/test_msl_beta_fit_accuracy_envelope.py`). The fitted `beta` of a solved line differs from the Hammerstad–Jensen closed form by an amount that is not attributed (see [known limitations](known_limitations.md)). A metal strip from `add_thin_conductor` is a zero-thickness sheet; its copper thickness is solved when it is drawn as a PEC `Box` (see [known limitations](known_limitations.md)). With fewer than the default 16 CPML layers above the line, the absorber can return up to 0.2 % of the driven power, and the column power of S can exceed 1 by about 2×10⁻³ on a matched thru and 1×10⁻² on an open-stub notch (**diagnostic**, one board and one mesh; see [known limitations](known_limitations.md)). |
| Surface-impedance sheets and lossy films | **limited** | `add_thin_conductor(..., surface_impedance_f0=...)` supports patterned shapes that are sheets — placed on ONE node plane on the grid, no thicker than one local cell along their normal — on its documented uniform and graded-mesh paths. The f0 sheet loads the edge set of the PEC sheet on the same cells, with the outermost rows of a rectangle conducting up to its drawn edge; **validated** — a resistive strip is solved at its drawn width by the f0 model with its edges on or between grid nodes and beside narrower or wider cells, and by the lossy-film model with its edges on grid nodes (`tests/unit/materials/test_sheet_footprint_width.py`). `add_thin_conductor` below the PEC threshold (`sigma_bulk` under 1e6 S/m, no `surface_impedance_f0`) is one resistive film on the tangential E edges of its declared node plane, on uniform, graded and multi-device runs. A lossy film, Box or not, must realize its drawn area within 1 % in equivalent length, or it is **refused** unless `snap="declared"` is passed (`tests/contracts/test_film_drawn_size.py::test_t1_box_area_strict_refusal_and_declared_warning`); along an axis where its current ends, a Box film of up to 35 ohm per square is judged by its solved size instead, like a PEC sheet (see the row on sheet edges below); a non-Box lossy film must also occupy one cell layer, and preflight warns when its round or slanted edge can make its loss more than about 10 % too high (`film_edge_loss`, `tests/contracts/test_film_edge_loss.py`); `eps_r != 1` on a lossy film, a film on a PMC face or normal to a 2-D model's invariant axis, an f0 sheet sharing edges with a lossy film, and a film edge inside a design box are **refused**. A Box f0 sheet is judged by `sheet_effective_size` like a PEC sheet (`::test_t3_f0_sheet_effective_size`); a non-Box PEC or surface-impedance sheet with edges along the grid axes gets an area-based size check when its declared area is available (`tests/contracts/test_c16_unified_conductor_coverage.py::test_a_straight_sheet_of_any_shape_keeps_its_size_check`), and a round or slanted one a warning that its solved size is not known (`sheet_outline_unjudged`, `::test_t6_round_pec_and_f0_sheets_are_named_without_a_size`). A Box lossy film on a traced mesh is judged only on the concrete grid (see [known limitations](known_limitations.md)). An f0 sheet is a penetrable film that loads tangential E only. It has the resistance of one metal face and no thickness, so a strip reads 1.4 to 4.2 times the conductor loss of a copper foil, by the mesh (see [known limitations](known_limitations.md), #3676). With a PEC face one cell behind it, a field with E normal to the sheet passes into that gap and the sheet adds no conductor loss (a closed cavity with f0 sheets one cell inside its walls); with only air and the absorber behind it, the sheet carries the conductor loss (a probe-fed patch and its ground plane as f0 sheets); other spacings to a conductor behind the sheet are not measured (records kept with the project). A wall one cell in front of a PEC face that must carry loss for every field orientation should use `add_wall_loss` on that face (see [known limitations](known_limitations.md)). A current source, a lumped R, L or C, the absorber, an incident wave and a waveguide port that act on a sheet's edge enter through the sheet's own update (`tests/unit/sources/test_current_on_impedance_sheet.py`). It is not a general dispersive conductor model. |
| Wall loss on PEC faces | **limited** | `add_wall_loss(...)` on uniform and graded `run()` / `forward()`; `shape=` names an added PEC solid by identity, `faces=` names PEC domain faces. Rs is frozen at `f0`, magnitude only. A `Cylinder`, `Sphere`, `PolylineWire`, `OrientedBox` or imported `MeshShape` loses as its drawn surface, not as the mesh's stairs, on cells of equal size across it and with several cells in each gap beside it: a round wire in a square shield loses 0.93, 0.95 and 0.98 times the closed form with 4, 8 and 16 cells per radius in a resonator run, and 0.87, 0.92 and 0.96 times with the static current of the mesh (`tests/unit/materials/test_wall_loss_drawn_surface.py` holds the static values to within 5 % at 16 cells); every other shape except `Box`, and every subclass, keeps the loss of the stairs, and so does a slanted or curved body while a cell at its open surface is taken by solid metal of such a shape or lies next to it (see [known limitations](known_limitations.md)). The current must be resolved: where a narrow strip of width w enters a wide one, the wide strip's loss reads low: at 0.5 to 1 GHz, against a static solution, by 34, 26 and 21 % on cells of 1.5, 1.0 and 0.74 w, and by 7 to 8 % with cells of w/4 at the joints alone (a stepped microstrip line). A lossy face or solid may run into the absorber and stays lossy there. An air-filled guide of 22.86 x 10.16 mm with lossy walls and absorbing ends attenuates TE10 by 0.984 to 1.016 of the closed form from 8 to 12 GHz with 9 cells across, 0.998 to 1.004 with 18 and 0.9996 to 1.002 with 36; the graded-mesh solver gives the same with 9 equal cells (`tests/oracle/test_wall_loss_into_absorber.py`). The opaque PEC geometry and port admission are preserved. A 30 × 12 × 24 mm PEC cavity's TE101 Q matches the closed form per wall pair within 9.6e-3 at 1.5 mm, 4.2e-3 at 1.0 mm and 2.4e-3 at 0.75 mm (the z pair, the largest error at every mesh); on each pair the error falls with every refinement, at observed order 2.0 (record kept with the project). With `precision="float64"` the uniform 1.5 mm and graded cavity Q equal the float32 Q within 4e-7 relative, so both sit the same distance from the closed form (measured; record kept with the project); always-on oracle `tests/oracle/test_wall_loss_cavity_q.py`. The single-device per-drive lumped/wire S-matrix scan, including two-port `run(compute_s_params=True)`, accepts wall loss on uniform and graded meshes. The scan with `devices=` refuses it. For concrete positive frequencies and concrete `f0`, each `Result` carrying `s_params` reports `f0` and the endpoint ratios √(f0/f) in a `wall_loss_band_centre_rs` diagnostic per wall entry. **Route equivalence only** — for lumped and wire ports on matched cells, direct uniform and constant-profile graded scans agree with the existing uniform single-port main record within 1e-4 of peak complex S11 at every tested frequency. The short closed-box runs warn about settling and passivity. The two-port test exercises both drive columns (`tests/contracts/test_wall_loss_s_scan.py`). The uniform single-wire main record bypasses the scan. In a separate three-mesh uniform scan of a six-slab TE101 cavity, the fitted unloaded Q differed from the closed form by +0.057%, −0.113% and −0.157% at 1.5, 1.0 and 0.75 mm with fixed surface resistance. The resonance moved toward the unloaded reference but missed it by 0.856, 0.513 and 0.378 reference bandwidths, exceeding the 0.1 limit. The wire had no fixed radius and its coupling changed with the mesh. These results do not establish narrow-band resonance accuracy or antenna efficiency. **A solid strip between two microstrip ports** (`compute_msl_s_matrix`, the strip lossless at both ports): on a measured gold line, 51 µm by 9 µm on 75 µm of GaAs (Rautio and Demir, IEEE T-MTT 2003), its loss is 0.93 of the measured mean in the median from 2 to 19 GHz, and 0.86 to 0.94 of the authors' converged calculation from 10 to 20 GHz. The two finest of four meshes differ by at most 1.6 % from 4 to 20 GHz (Rs taken at 10 GHz and scaled by √f, the dielectric loss added from a formula; record kept with the project). On a 44.5 Ω board line with 3 cells through the board, the loss per length read from S21 is 8 % below the static current calculation; read from the power along the line it is 3 % below in the mean over the band and 9.9 to 10.8 dB/m against 10.55 along it (`tests/oracle/test_microstrip_conductor_loss.py` holds the power reading). With 6 and 9 cells an earlier version read 6 to 10 % low from S21. Surface roughness is not modelled. Unsupported lanes are refused below. |
| Lumped and wire-port S-parameters | **limited** | `run()` returns the full S matrix of lumped ports on uniform and graded meshes, on one device or several, with explicit `s_param_freqs` or on the default S bins (`compute_s_params=True` or no S argument), whatever number of the ports is driven; each port of a set adds one solve (`tests/contracts/test_lumped_default_scan.py`). `forward(port_s11_freqs=...)` returns the columns it measures (guide, "Which columns forward() measures"). Every lumped and wire record forms S with the same power waves, from the voltage over the whole gap and the voltage of the port's source (`tests/contracts/test_port_power_waves.py`); an element on the port's edge and the capacitance of its cells count as part of the structure. On one device, uniform or graded, `run()` returns lumped and wire-port S on a model with periodic axes, also with the port's current loop across the seam; for port-cell S (with `reference_plane_cells` too, on one device and a uniform mesh with wire ports only) every column, a passive port's too, equals `forward(port_s11_freqs=...)`'s, which drives each port in turn on one device (`tests/contracts/test_forward_uniform_matrix.py`, `tests/contracts/test_run_forward_one_pipeline.py::test_periodic_seam_port_s_equal_requests`, `::test_periodic_seam_two_port_run_s_equals_one_drive_per_column`). On the uniform mesh a translation of the cell across the seam leaves `forward()`'s S11 within 1e-4 of peak |S11| summed over the bins, and so does the PEC/PMC image cell of an x-directed wire dipole array (`tests/unit/ports/test_periodic_port_seam.py`; measured 1.6e-6 and 1.8e-6); multi-device runs refuse periodic axes by name. S with a Kerr material (`chi3` not 0) is **refused** by `run()` and `forward()`. Two ports on one E edge each count the other as a load. Use the calculation API and evidence limits for the selected port family. Do not interpret these discrete feed models as calibrated transmission-line modes. The port current is recorded but not used for S, except with `reference_plane_cells`. S refers to the port's own resistor. It is not calibrated to a plane on a line. `add_port(..., extent=h, radius=a)` declares a physical probe-pin radius up to 0.2 times the transverse cell (`tests/unit/ports/test_wire_port_radius.py::test_radius_requires_extent_and_resolved_pin_above_bound`); a larger radius, axial grading across the port, a Debye/Lorentz material on the pin's own edge on several devices, a pole that varies in space there, and paths other than second-order 3-D Yee `run()`/`forward()` are **refused**; resolve a larger pin with a coax feed or a volume wire. Omitting `radius` retains the prior probe model. For a PEC `PolylineWire`, let d be the smaller mean transverse width on each leg. The thin-wire radius must be at least 0.005 d, at most the lattice radius and strictly below 0.5 d. At 0.5 d on all legs, volume sampling begins. Short axial cells no longer select volume sampling. Former volume wires can become filaments or be refused. To keep a volume, refine the transverse mesh to d ≤ twice the radius and cover cell centres. `radius=0` selects the lattice filament. See the [wire placement limits](#refused-inputs). A lumped/wire S request (`compute_s_params=True`, `s_param_freqs=` or `s_param_n_steps=`, or `run()` with no S argument where it forms lumped/wire S) is **refused** before the first step, uniform or graded, on one device or several, on a model that also declares a microstrip, waveguide or Floquet port or a TF/SF source, whether or not that entry drives, so also when it is the model's only drive (`run()`: "run(compute_s_params=True) has a single result schema for add_port(...) lumped/wire ports"; `forward(port_s11_freqs=...)`: "cannot be combined with specialized or non-port excitation families"). `run()` and `forward()` admit one top/bottom coaxial port on the one-device float32, second-order 3-D Yee lane, uniform or graded with uniform cells throughout the feed, with CPML on all six faces and no periodic axis or TF/SF source. They return the coax port's S11 at its reference plane (row "A coaxial port"). Other S-port families, conformal PEC, subpixel smoothing, and `eps_override`/`sigma_override` cannot accompany the coax port. The shell must remain at least one whole cell from each lateral absorber. With a plain source or a 0-ohm port an explicit request is **refused** ("Lumped/wire S-matrix requests do not support plain sources / 0-ohm ports"), and `run()` with no S argument warns and returns no S. Use `compute_mixed_s_matrix(...)` for lumped/wire + microstrip S, or `run(compute_s_params=False)` for fields. With `reference_plane_cells` on every wire port, two or more, single-device uniform-mesh `run()` returns S in one wave definition, S = B·A⁻¹ over both drive passes, referred to the measured line impedance (Re Zc), with its phase moved to the port planes along the measured β. The single-mesh lock compares one 16 mm thru with rfx's own flux estimate (`tests/locks/test_refplane_port_waves.py`). Graded and multi-device `run()` refuse the option. Planned — tracker 1373 (one port V/I measurement layer on every path). |
| Coaxial-line reflection | **limited** | `compute_coaxial_line_reflection(...)` requires float32 precision, a three-dimensional second-order uniform Yee grid, CPML tokens with positive thickness on every boundary face, `cpml_axes="xyz"` (the only accepted value), positive lateral absorber clearance, no periodic axes, and exactly one `face="top"` coaxial port. It is documented over the stated frequency, termination, impedance, and mesh ranges, not as a general coaxial-network solver. The coax drive launches the TEM mode of the cross-section on the grid. The line ends at its declared extent without the former open stub behind the termination; earlier loss and termination readings are not current accuracy evidence. The result carries `settling_db` and `settling_witness`, judged against the two-port's −40 dB bar; the `eps_scale` path returns `nan` and an undetermined witness (`tests/unit/sparams/test_coaxial_line_settling.py`). |
| Coax-to-microstrip transition | **not supported (deprecated); removed after 2.3** | `compute_coax_msl_transition(...)` is a diagnostic cross-family calculation, not a validated transition. Before stepping it runs the sheet-size verdict (unless `skip_preflight=True`) and the line-stub admission; the other preflight families are not run on this path (`rfx/sparams/coax.py::compute_coax_msl_transition`). The returned matrix carries more power out than in, so it is not passive; the call refuses it by default (`strict_passivity=True`, raising `ValueError`), and `strict_passivity=False` returns the diagnostic matrix with a `UserWarning` instead. No magnitude from this path is usable as an absolute power reference, and the result remains experimental. It differs from 2.3.1, whose coaxial line had another impedance than its drawn radii. For a result you can cite, use `compute_msl_s_matrix(...)` and the coaxial calculators separately, each within its own documented validated range. Listed in [known limitations](known_limitations.md). |
| Mixed lumped/wire + microstrip S-parameters | **experimental** | `compute_mixed_s_matrix(...)` is diagnostic and not in the validated set. Off-diagonal magnitudes come from the Poynting flux on the microstrip and the loss in the receiving port's own resistor (`tests/contracts/test_mixed_port_loss.py`), and absolute magnitude has no external-solver comparison; off-diagonal phase mixes two reference-plane conventions. With `enforce_passivity=True` (the default) the returned diagonal is a jointly SVD-projected value, not the raw per-family measurement — read `S_raw` / `passivity_correction` for what was measured. Like the transition row above, this cross-family calculator is not pursued further before 2.0. |
| Nonuniform meshes | **limited by feature** | See the table below. Support for one observable does not imply support for another. |
| Dimension gradients by mesh deformation | **limited** | On a graded mesh the design variable is a traced `dx_profile`, `dy_profile` or `dz_profile`. Stretching the cells moves what sits on them, so `jax.grad` or `jax.jvp` of `forward()` gives the derivative with respect to a metal edge's position or a dimension. Metal on such an axis is declared with `add_pinned_sheet(...)`, and ports, probes and sources given in metres need `Simulation(nominal_profiles=...)` (see [Design regions](../public/design/design-regions.mdx), "The mesh as a design variable"). **Validated**: a pinned patch's edge gradient matches a central difference within 1.5×10⁻² on four deformations (`tests/unit/autodiff/test_pinned_sheet_on_traced_mesh.py::test_patch_edge_gradient_matches_a_central_difference`); `forward(ringdown=...)` on a traced profile equals the concrete call within 10⁻⁴ of max\|S\| and its gradient passes the early-start witness (`tests/unit/sparams/test_ringdown_traced_mesh.py`). **Waveguide position** — On one device, `forward()` can translate a pinned guide along either transverse axis. Use two interior windows with equal and opposite total changes and a fixed cell between each window and every aperture. For a +z WR340 feed through the lid of a PEC box with a lossy dielectric, the largest complex dS11/dy difference from a ±0.05-cell central difference was 3.35×10⁻⁴ of the peak derivative over 601 bins at 2.2–2.7 GHz on three graded meshes. The primal matched `run()` exactly and doubling the record changed the derivative by at most 4.60×10⁻⁷ of the longer record's peak (measured; record kept with the project). These checks establish agreement on each discrete mesh. The changes in S11 and dS11/dy grew on the second refinement, when the realized load edge shifted. These meshes do not establish continuum convergence (`tests/contracts/test_waveguide_translation.py`). These patch and ringdown measurements are float32; the graded NTFF derivative checks below use float64. This is a different route from a gradient with respect to a declared shape's size or position (a sphere radius, a box corner), which is **refused** (`admission:shape-gradient`). Under `jax.jit` or `jax.vmap` the cells a Drude, Lorentz or Debye medium occupies follow the traced cell centres, so the time-step admission judges every subset of the poles that could share a cell, and it refuses more than 8 distinct poles (equal-valued poles count once; a `Sphere` radius traced by `jax.jit` or `jax.vmap` meets the same limit). `jax.grad` and `jax.jvp` without `jax.jit` judge concrete cells and have no such limit (`tests/contracts/test_traced_pole_cap.py`). **Several devices** — in one process, `forward(distributed=True)`, also with `ringdown=...`, takes a traced profile when `dt=` is pinned and `nominal_profiles` is given for each traced axis. On two and three devices the gradient of the ring-down S equals the one-device gradient within 10⁻⁴ of its peak and passes the same witness, in float32, on a CPML resonator with a wire port (`tests/contracts/test_multidevice_graded_profile.py`; also measured on two and three GPUs). On GPUs take the gradient outside `jax.jit`, or start Python with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`. On virtual CPU devices inside `jax.jit`, give the process more CPU threads than devices: a run on three devices with two CPUs waited forever at the pole identification and XLA ended the process; four CPUs completed it. Devices of more than one process are refused with a traced mesh. A flux monitor on a traced mesh remains refused. Face-centre NTFF carries traced cell areas, sample positions and normal collocation weights on single-device, fixed-topology graded meshes with pinned `dt`. Radiated power and directivity preserve tracers through JAX post-processing. Power and complex-field FD checks, longer-record witnesses, grad/JVP contraction and plain/jit/vmap/remat JVP checks are covered by `tests/unit/autodiff/test_ntff_traced_far_field.py`; these check discretised derivatives, not absolute far-field accuracy. In the test's scene, a stretched metal plate behind 4 absorber layers, radiated and delivered power disagree by 5.7%, and their derivatives by 0.052 against a 0.02 limit. With 8 or 12 layers and nothing else changed these are 0.8% and 0.005. A 1.5 times finer mesh that keeps 4 layers still fails (6.2% and 0.061), so give the absorber more layers before you refine the mesh. The balance is not established for a stretched vacuum region, nor is its convergence to the continuum. NumPy-only pattern and gain helpers raise `ntff:numpy-postprocessing` on traced inputs. Legacy node far-field transforms and traced multi-device/subgridded NTFF remain refused (`tests/unit/autodiff/test_ntff_traced_graded_refusal.py`). |
| Record length for dimension gradients | **checked cases only** | On one device, two float32 `forward()` tests compare the derivative of each read with a 1.5× longer record, twice. Each difference is at most 1% of the longer derivative magnitude at each frequency. In a vacuum box one moving x node changes two adjacent cell widths. The derivative at the 160th Ez probe sample stays fixed. The probe spectrum and one adjacent Ez plane pixel are checked at 6, 8 and 10 GHz (512, 768 and 1152 steps). The field value witness remains undetermined. In a wire-fed patch one edge displacement changes eight widths together. The plain complex S11 derivative passes at all 13 frequencies from 10 to 16 GHz (4000, 6000 and 9000 steps). Other deformations and reads need their own check. See `test_traced_probe_gradient.py` and `test_traced_s_gradient.py` in `tests/unit/autodiff/`. |
| Float32 reverse-mode gradients of traced SI Lorentz/Drude strengths | **range limited; warns by default** | This is a float32 exponent-range limit. In the 30 x 16 x 16 mm one-Drude-pole reproduction, the CPU gradient is exactly zero below source amplitude 0.108 (graded) or 0.0153 (uniform); a GPU that keeps subnormals reaches zero only near 1.4e-45. The run raises `AccuracyWarning` by default where the backend can make host callbacks (CPU, or a GPU process with a CPU device); `RFX_POLE_UNDERFLOW_CHECK=0` turns it off (read at trace time; a cached compile keeps its setting). On a backend without host callbacks (Apple mps, or a GPU process with no CPU device) the check is off by default and `RFX_POLE_UNDERFLOW_CHECK=1` is refused by name; there the gradient still underflows as described above (exactly zero below the thresholds where subnormals are flushed) with no warning. Use `RelativeStrength(reference, value)`, or `precision="float64"` inside `jax.enable_x64()`; reverse equals forward within 7.5e-16 in the float64 reproduction (measured; record kept with the project). |
| Frequency and Q of one resonance, per cell (traced poles) | **limited** | `forward(ringdown=...)` returns its fitted poles, and `out.ringdown.pole(f_target)` returns one pole's frequency and 1/Q as traced values, so one reverse pass gives df/dεr or d(1/Q)/dσ in every cell. Validated on one case: a closed PEC box in vacuum, its lowest resonance, a uniform mesh, float64. There the cell sums match their closed forms to 3.7e-5 over three meshes (1.0 mm in `tests/oracle/test_traced_pole_output.py`; 0.75 and 0.5 mm measured, record kept with the project). The sums test the total only; no closed form tests how the sensitivity is spread over the cells. One further gradient has a closed-form check: on a closed PEC box whose two x walls are resistive `add_thin_conductor(..., surface_impedance_f0=...)` sheets, d(1/Q)/dRs of TE101 near 8 GHz is 0.57 %, 0.21 % and 0.09 % below λ²/(ωμ0a³) at 1.5, 1.0 and 0.75 mm (1.0 mm in `tests/oracle/test_sheet_rs_pole_derivative.py`; the others measured, record kept with the project). With no unique pole near `f_target` both values and their gradients are NaN, and `gradient_witness(pole_target=...)` reports that it cannot judge. When the parameter breaks a symmetry on whose node the source or a probe lies, these slopes can be wrong and pass; `rfx.ringdown.pole_slope` fits the slope to the derivative's own record instead, one parameter per call, and is checked in one closed cavity against its closed form (`tests/unit/sparams/test_ringdown_pole_slope.py`). On one closed uniform float32 test box, the gradient of an S-parameter objective from `jax.grad` and from `jax.jit(jax.grad)` agrees within 1e-4 once the record's `report.ok` and early-start `gradient_witness` pass (`tests/unit/sparams/test_ringdown_forward.py::test_plain_and_jitted_gradients_agree_on_a_witness_passing_record`, weekly lane); on a shorter record the two differ, and the witnesses reject that record. Gradients of the pole outputs under `jax.jit`, other scenes, graded and multi-device runs, `vmap` and `remat` were not measured this way. |
| Ring-down identification memory | **limited** | Pole identification checks its memory need against `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES` (4 GiB by default) before each of its two stages allocates: the pencil, then the residue fit. Identification runs in the settling witness of an S-parameter run and in the completion of `run(ringdown=...)` and `forward(ringdown=...)`. A fixed-record completion run checks both stages for its main window before its first time step and raises `IdentificationMemoryRefused` there; its static residue-fit estimate uses the full pencil capacity, including growing poles, and the fit is checked again at its actual rank. Checks of `run(ringdown=..., until_identified=True)` can refuse after steps were taken. In an S-parameter run without `ringdown=` the settling witness reads `undetermined` and warns with the estimate, and the S-parameters are still returned. In a completion run, an early-start check window that would need more fails only that check (`WE`) and keeps the completed S-parameters. The need grows with the identification window and the number of channels: identifying the window from T/4 to T of a one-port WR-90 waveguide record of 131,328 steps (98,495 samples on each of the port's four voltage and current channels) needs 6.97 GiB (measured; record kept with the project). By the same estimate, on this WR-90 record `run()`'s default record (20 periods of `freq_max`) and the default `until_decay` cap of 50,000 steps stay below the bound; a hand-set `n_steps` can exceed it, and so can a scene with more channels. To identify a longer record, set `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES` to a larger number of bytes (any positive number, or `math.inf`) before the run. A completion run has two more remedies: a later `RingdownSpec.window_start` shortens the window, and fewer extra `RingdownSpec.identification_probes` leave fewer channels (each port's voltage and current channels stay). The settling witness takes its windows from the record and its channels from the ports and probes, so there only the bound, a shorter `n_steps` or fewer recorded channels lowers the need. Before it touches any record, the witness estimates its own record copies from the shapes, thirteen complex128 copies of every recorded sample (stage 0), and reads `undetermined` with that estimate when they exceed the same bound; at the default bound that is above about 20 million samples, for example 10,000 probes over 2,000 steps. Known drive waveforms and a caller's conversion of its records to host memory are outside this estimate. A `forward()` that reads no S-parameter, DFT-plane, NTFF, flux or current-moment output computes no settling witness (`tests/contracts/test_identification_memory_bound.py`, `tests/contracts/test_settling_witness_record_memory.py`). |
| Ring-down identification record | **supported** | `rfx.ringdown.identification_record(result)` exports the series from which identification read its windows for one concrete `run(ringdown=...)` or `forward(ringdown=...)` result on a uniform or graded mesh. The read-only float64 matrix has one row per original step, each wire port’s voltage and current followed by the identification probe fields. Column metadata names the quantity, unit, port or probe, snapped cell and offset from the step start (1.0·dt for voltage and E, 0.5·dt for current and H). The record gives `dt`, `n_record`, window bounds, use or skip reasons, available status and named arguments for the final completion’s identification calls. It excludes stop checks under `until_identified=True`. Each `run()` fit receives the whole series with absolute bounds. `forward()` counts from zero in each `main` and `earlier_start` slice, using `n_record` as the completion horizon. The record uses the `rfx.ringdown.identify` signature for the options passed to its shared pole extraction. The callback skips the host residue fit. There is no `short` callback and the final completion status requires the lazy `report`. Even without export, both paths record the channel layout and arguments for attempted fits. Each `run(ringdown=...)` retains the host probe record, hashes its internal columns and hashes each final fit input, which can increase storage for copies and pickles. Each `forward(ringdown=...)` hashes windows inside the existing identification callbacks and returns their SHA-256 digests in one uint32 leaf when they run. The export verifies only those forward windows. Other rows come from the supplied result and are unverified. The export runs no identification, completion or report and changes no S-parameter, pole or report value. It raises `ValueError` for missing inputs, traced values, batches (select one with `jax.tree_util.tree_map(lambda a: a[i], result)`), mismatched window bytes, layout, port weights, cell widths, `dt` or options, or probe precision loss in a callback window. With traced graded cells, nominal port weights used by the callback must match the realized weights. **Validation** in `tests/contracts/test_ringdown_identification_record.py` compares fit windows byte for byte after conversion to float64 for both meshes and modes with JAX 64-bit mode off and on. It compares records across entries for uniform ports and probes and graded ports, and checks graded port voltage against the negative line integral of Ez and current against the loop integral of H. These checks cover the inputs to pole identification. |
| SBP-SAT/subgridding | **not documented** | No current public workflow. `add_refinement(...)` on a uniform mesh selects the subgridded path, which is **refused** by default (`validation="production"`); `validation="research"` runs it with an `ExperimentalSubgridWarning`. Use a graded mesh (`dx_profile` / `dy_profile` / `dz_profile`) for local resolution. |
| ADI | **removed** | `solver="adi"` raises `ValueError`: "ADI was removed in 2.1: its unmatched absorber, half-cell interface error and unstable interior PEC outweigh the median 1.22x time-step gain." Use the default Yee solver. |
| Distributed execution | **supported** | The joined plane, flux, NTFF and current-moment record and a snapshot slice are returned on every device, so such a record must fit on one device. Full field snapshots are returned as one copy: split along x over the devices when their number divides the x cells, else joined in host memory and returned on the CPU device. With x cells that do not divide, a traced run and a session without a CPU backend (for example `JAX_PLATFORMS=cuda`) keep whole frames on every device. A run on several processes keeps one whole copy per process. The runner is `shard_map`-based and cuts the grid into equal slabs along x; the retired `pmap` runner raises. Each item below is compared with a one-device run of the same model on two CPU devices on every PR; the weekly lane repeats the record, media, gradient, directivity, absorber-face and PMC comparisons on three CPU devices, closed-box TF/SF on three and four, and microstrip, lumped-port and wire-port comparisons on three. On uniform and graded meshes, `run(devices=...)` and `forward(distributed=True)` return probe records, the S-matrix of excited single-cell lumped ports and of wire ports, NTFF records with the far field, `directivity()` and `radiation_pattern()`, flux monitors, DFT plane probes, field snapshots and current moments (uniform: `tests/unit/runners/test_distributed_record_*.py`, `test_distributed_ntff.py`, `test_distributed_uniform_directivity_parity.py`, `test_distributed_lumped_port_s.py`, `test_distributed_wire_ports.py`, `test_forward_distributed_uniform.py`; graded: `test_distributed_graded_records_*.py`, `test_distributed_nu_ports.py`). Debye, Lorentz and Drude media, one-plane lossy films, PEC sheets and wires, and PMC faces are compared on both meshes (PMC faces on a graded mesh with poles, sheets, films, wires, ports, DFT planes, flux and snapshots: `tests/contracts/test_graded_magnetic_wall_devices.py`; `test_distributed_uniform_forward_media_parity.py`, `test_distributed_graded_run_poles_parity.py`, `test_distributed_dispersive_cpml_*.py`, `tests/contracts/test_multidevice_sheets_wires.py`, `tests/contracts/test_film_one_plane.py`). Closed-box TF/SF on a uniform grid runs on 1–4 devices. Multi-device runs carry passive lumped ports on both meshes and passive wire ports on a graded mesh. The S column of a passive lumped port comes from an added solve that drives it. On a graded mesh the gradient through `eps_override`, `jax.jvp` and the checkpointed gradient match one device (`tests/unit/runners/test_distributed_graded_derivatives_parity.py`). Uniform `forward(distributed=True)` accepts whole-grid permittivity, conductivity, PEC mask and relaxed occupancy. Probe gradients for the three continuous arrays are compared with one device in `tests/unit/runners/test_forward_distributed_uniform.py`. `checkpoint_every` with one length runs on both meshes (`tests/unit/runners/test_forward_distributed_uniform.py::test_checkpoint_every_keeps_record_and_gradient_and_saves_memory`). `checkpoint=True`, design boxes, permeability and RLC overrides remain unavailable on uniform slabs. Microstrip ports run with `run(devices=...)` on both meshes and give the one-device fields, probes and DFT planes (`tests/unit/runners/test_distributed_msl_ports.py::test_msl_fields_and_planes`), and `compute_msl_s_matrix(devices=...)` gives the one-device S-matrix (`tests/unit/runners/test_distributed_msl_s_matrix.py::test_msl_s_matrix`); `forward(distributed=True)` with microstrip ports gives the one-device fields on both meshes, and on the graded mesh also under `eps_override` and `sigma_override` (`tests/unit/runners/test_distributed_msl_forward.py::test_forward_fields`). Refused by name on both meshes and both entries: waveguide, coaxial and Floquet ports, periodic axes, Kerr materials, open-slab, oblique and graded TF/SF, conformal PEC, subpixel smoothing, wire ports with reference planes (a wire port with a radius runs with the one-device radius model, `tests/contracts/test_multidevice_wire_radius.py`), passive wire ports on a uniform mesh, a PMC face together with a wire port or lumped-port S on a uniform mesh, `exchange_interval` other than 1, and an enclosing `jax.jit` on GPUs with CUDA command buffers on. On x86 CPUs, a block holding Debye and Lorentz poles together on a graded mesh with CPML stays within the accumulated rounding law on 2 and 3 devices in all 12 compared records (at most 0.16 of the allowance, the same worst step at 400, 800 and 1600 steps). The probe spectrum over 2–10 GHz differs from one device by at most 2.0×10⁻⁷ of its maximum for a block through both x absorber faces and 6.8×10⁻⁷ for a block at the x-low face (2 devices, 400, 800 and 1600 steps), with every realized coefficient and drive bit-identical to one device (record kept with the project). A closed box with a PMC or a PEC wall on a uniform mesh gives on 2 devices fields bit-identical to the one-device run over 400 steps, on x86 and arm64 CPUs (record kept with the project). On GPUs the RT5880 probe-fed patch with a wire port (`tests/crossval/rt5880_patch/`, uniform mesh at h/4, h/8 and h/12) gives on 2 and 3 devices every compared record bit-equal to one device: fields, probe record, S11, Zin, far field and pattern cuts (on 3 devices the probe record, S11, Zin, far field and pattern cuts were measured again on the 2.0.0 cut commit, RTX A6000); at h/12 (52.7 million cells) three GPUs took 607 s against 870 s on one (record kept with the project). On GPUs the graded tutorial board (μr = 1) and the same board with a 50 Ω port give a probe record bit-equal to one device over 65552 steps: on 2 devices on the 2.0.0 cut (RTX A6000), and for the tutorial board also on 3 devices on the commit that introduced the whole-grid material assembly; with a μr = 1.3 block the H update coefficient differs by one float32 ULP in 25 cells and every H cell stays within the accumulated rounding law, at most 0.56 of its allowance (0.40 before the whole-grid material assembly; record kept with the project). Graded models without Debye or Lorentz poles and with float32 materials form their material coefficients slab by slab, with the cell-width fractions divided on the host; on two RTX PRO 4000 a small magnetic model then gives the one-device probe record and final fields bit for bit (record kept with the project). Other graded models use the whole-grid route in a single-process run with concrete (untraced) materials and a CPU backend in the JAX process, which is the default. Without these they too go slab by slab: with `JAX_PLATFORMS=cuda` (no CPU backend) it warns once (`RuntimeWarning`, "no CPU backend in this JAX process"); under a traced `eps_override` (`jax.grad`, `jax.jvp`, `jax.vmap`) or on several processes it does so without a warning. On 3 RTX A6000 on the 2.0.0 cut with `JAX_PLATFORMS=cuda`, the probe record of the two graded boards (the tutorial board; a board with a 50 Ω port) differs from one device by up to 68 float32 ULP of its peak, and the port board's S11 and Zin and both boards' far field stay within 2.5×10⁻⁶ of their peaks; on the tutorial board the whole difference was traced to 12 permittivity coefficients one ULP apart at dielectric corner edges (record kept with the project). With `cuda,cpu` in `JAX_PLATFORMS` an untraced single-process run with poles takes the whole-grid route. |
| Multi-device ring-down completion | **limited** | For a fixed record in one JAX process, `run(devices=..., ringdown=...)` and `forward(distributed=True, ringdown=...)` complete S11 for one driven wire port on a uniform or graded mesh. With N wire ports (N ≥ 2), graded `run()` drives each port in turn for the ordinary `result.s_params`, as it does without `ringdown=`. Only the main driven column of `result.ringdown.s_params` is completed. The remaining columns are NaN. Additional probes can help identify poles. To complete probe spectra, use a separate model without ports. The identification memory check applies before the first step on every supported path. `until_identified=True` requires one device. `tests/contracts/test_multidevice_ringdown_completion.py` and `tests/contracts/test_multidevice_two_wire_completion.py` compare one device with two and three logical CPU devices. The three-device comparison needs three CPU devices at process startup. A check with two devices skips that comparison. GPU parity requires a separate check. |
| Far-field tail completion | **not included** | `ringdown=` preserves the joined NTFF records. The far field uses only the simulated steps. |
| Graded multi-device gradients of lumped and wire S11 | **limited** | In two lossy PEC boxes, the complex S11 derivative with respect to the fill permittivity passes a [longer-record check](#distributed-gradient-witnesses) at 3, 7 and 13 GHz. |
| Graded multi-device gradients of NTFF fields, radiated power, peak directivity and flux | **limited** | For one dielectric block crossing the slab boundary, the derivatives pass a [longer-record check](#distributed-gradient-witnesses) at 8, 11 and 14 GHz. |
| Lumped RLC elements on multi-device runs | **limited** | `add_lumped_rlc` runs on uniform and graded `run(devices=...)` and `forward(distributed=True)` through the one-device element update (`tests/contracts/test_multidevice_lumped_rlc.py`). A lone resistor or folded R/C matches one device within 9 float32 ULP of each probe's peak per step. An element with its own time update (series, or with an inductor) is not bit-stable across compiled forms even on one device, so in a box with absorbing boundaries it is compared by the accumulated field law and by the probe spectra (within 1e-4 of one device) at 400, 800 and 1600 steps. In a closed box such an element has **no one-device comparison**: the box's high-Q modes cannot be identified from these records, so the test checks only that the element acts, its realized cell, and that run and forward agree bit for bit. Component-value overrides (`rlc_values_override`), elements with PMC faces, and uniform-mesh elements on a PEC face or a realized PEC edge are refused. |
| Surface-impedance sheets on multi-device runs | **supported** | `add_thin_conductor(..., surface_impedance_f0=...)` runs on uniform and graded meshes through `run(devices=...)` and `forward(distributed=True)`: each slab applies the one-device sheet update to its own rows, also when the sheet lies on a slab boundary. On a graded mesh with CPML, a sheet on a slab boundary and one excited 50 Ω lumped port, three CPU devices give fields, S-parameters and probe records bit-identical to one device over 4000 steps, and every realized update coefficient is bit-identical. With soft point sources the three-device probe spectra are bit-identical to one device on x86 CPUs, and on arm64 CPUs differ by 1.3×10⁻⁵ (sheet on a slab boundary) and 7.3×10⁻⁶ (sheet beside it) of the largest bin of the E or H family over 256 steps, inside the 10⁻⁴ bound for a quantity summed over the record; the field difference is float32 rounding (record kept with the project). `tests/contracts/test_multidevice_f0_sheets.py` repeats both comparisons on 2 and 3 devices (1000 and 256 steps) and compares all E and H cells after 4, 8, 16 and 32 steps within 9 float32 ULP of the family peak. Refused before the first step: a sheet together with any TF/SF source or `exchange_interval` other than 1 on a uniform mesh, and a sheet with a Debye or Lorentz medium (`admission:sheet-dispersion`). S from one record with two excited ports stays refused (`admission:several-drives-s`). |
| Floquet/Bloch S-parameters | **experimental** | Excitation and diagnostic helpers exist, but there is no documented high-level Floquet S-parameter API. `compute_floquet_s_params` returns `tail_status = "cannot judge"` with `tail_reason` beside its S: it reads accumulated DFT planes, which hold no time record, so no record-end tail witness can be formed for it. |
| Lumped and wire port power (`rfx.port_power`) | **limited** | `tests/unit/farfield/test_port_power.py` compares accepted power with integrated radiation for a lossless dipole (three uniform or two unequal graded feed cells, 4–8 GHz), and with the available power times the accepted fraction from S11 for one lumped feed. It also checks a passive lumped load and a float64 permittivity derivative through `forward()`. Measured, not judged by a committed test: on the probe-fed patch of `tests/crossval/rt5880_patch` (cells h/4, h/8, h/12; `radius=0.05e-3` on the port) realized gain is within 0.22 dB and radiation efficiency within 0.006 of openEMS at every bin of its −10 dB band; the last refinement moves the gain by 0.011 dB at most. Without a radius on the port each refinement moves it by 0.04 to 0.11 dB and the steps do not shrink at every bin, because the feed's reactance then grows with every refinement. |
| Surface current on a PEC sheet or PEC domain face (`rfx.sheet_current`) | **limited** | `tests/unit/measurement/test_sheet_current.py` compares the map edge by edge with the in-loop current-moment monitor on a strip dipole (uniform and unequal cells, 6 to 10 GHz, within 1e-5), with twice the incident field on an endless sheet under a plane wave (8 to 12 GHz: within 0.067, 0.018 and 0.005 dB on 1, 0.5 and 0.25 mm cells), and with the port's own current on a microstrip between two 50 Ω ports (2 to 6 GHz, 3 mm from the port, within 1.6 dB on 0.75, 0.5 and 0.375 mm cells; the difference follows the standing wave of the mismatched line). `forward()` gives the same map as `run()`. One device, uniform and graded meshes. A resistive or impedance sheet, a solid conductor, a sheet in the absorber, subgridding and `stencil_order=4` are refused. The density at an outer edge of the metal grows as the mesh is refined, because the true current is singular there. |
| Flux monitors and DFT planes with oblique Bloch incidence | **limited** | On one device with a uniform mesh, `run()` and `forward()` return physical-field spectra. For a periodic slab, read the reflected and transmitted powers at `θ(f) = asin(sin θ₀ · f₀ / f)` in each propagating bin. Checked on one case against the Airy closed form at each bin's angle: a 10 mm slab (εr 2.2, σ 1e-3 S/m), TE, transverse wavenumber from 30° at 10.73 GHz, read over 7.4–14 GHz. On 1, 0.5 and 0.25 mm meshes the largest |R|² error falls 0.49, 0.12 and 0.030 dB and the largest |T|² error 0.021, 0.005 and 0.001 dB, at second order. The reflection null sits at 10.75 GHz on the two finer meshes, as in the closed form (50 MHz bins), and at 10.70 GHz on the coarsest. An empty cell passes all power within 4e-4 dB, and the tail beyond each record adds at most 3.4e-4 of the in-record DFT. A DFT plane reads the same |R| as the flux within 0.006 (`tests/contracts/test_oblique_bloch_flux_planes.py`). The 0.5 mm case is locked by `tests/oracle/test_oblique_slab_airy.py`. A plane or a point probe on the upper face of a periodic axis reads the field one period on. **At one fixed angle**, one run per frequency with `f0` at that frequency, read at `f0` alone: the same slab at 30° and 60°, TE (`"ez"`) and TM (`"p"`), 8–13 GHz in 0.5 GHz steps, on 1, 0.5 and 0.25 mm meshes. The largest error of \|R\|² is 0.0079, 0.0020 and 0.0005 for TE and 0.0017, 0.0004 and 0.0001 for TM, and that of \|T\|² is the same within 5e-5. Where the closed form reflects more than −20 dB, R is within 1.0, 0.24 and 0.06 dB. At 60° TM reflects less than −20 dB over the whole band, so R is judged there by its absolute error only. The frequency of the reflection null is not judged on this 0.5 GHz grid. The 1 mm case at 8 GHz is locked by `tests/oracle/test_slab_at_a_fixed_angle.py`. Other angles and structures are not checked; graded meshes, multi-device runs and NTFF are refused. Record kept with the project. |
| Monostatic RCS at normal incidence (`compute_rcs`) | **limited** | Measured on one body: a PEC sphere drawn as a 1e7 S/m fill, a = 15.9 mm, E along z, against the exact Mie series. Over ka 0.75–1.00, on three meshes whose staircase holds the sphere's volume (λ/76, λ/118, λ/166, λ at ka 1.00), `monostatic_rcs` and, with `subtract_incident_reference=True`, the E-plane and H-plane co-polarized far field at every sampled angle within 20 dB of the cut's peak are within 2 dB of Mie and converge: the difference falls with each refinement by steps that shrink (ka 1.00 backscatter: +0.42, +0.29, +0.20 dB; largest on λ/166 0.36 dB backscatter, 0.88 dB on the cuts). The staircase volume matters: on meshes chosen without regard to it, the staircase volume differs from the sphere's by up to ±0.3 dB, which moves the far field by about as much, and an earlier series on λ/40, λ/60, λ/80 stayed within 2 dB (largest 1.32 dB, ka 0.75–1.25) without showing convergence. Above ka 1.00 the volume-matched meshes were not run. This convergence is measured, not judged by a committed test. Before merge, a lock holds the λ/40 difference in a window per bin over ka 0.75–1.00 (`tests/locks/test_rcs_sphere_backscatter_window.py`) and a translation test holds two sphere positions within 0.05 dB over ka 0.75–1.20 and 0.06 dB at ka 1.25 (`tests/unit/farfield/test_rcs_translation_invariance.py`). Record kept with the project. |
| Complex slab transmission and reflection (`rfx.slab_coefficients`) | **limited** | Air on both sides. At normal incidence, a uniform mesh or one graded along the wave; a mesh graded across it is refused. `tests/oracle/test_slab_coefficients.py` (2-D uniform, and 3-D graded along x with periodic y and z, ±x) compares T and R with the complex Airy solution of a lossy slab (εr 2.2, 10 mm, 7.4–14 GHz) under `subpixel_smoothing=True`: the error falls at least three times per halving from 1 to 0.25 mm and ends below the mesh's own dispersion error, magnitudes within 2 dB, group delay within 1 %. On the graded mesh the cells on the two sides of each face are equal. On the uniform mesh with both faces 0.1 mm past a node it judges the error of R only (1 and 0.5 mm). Its gradient with respect to εr is within 2 %. Measured, not judged by a committed test: without smoothing and with the faces on nodes the largest error of T is 0.018, 0.0043, 0.0010 and of R 0.012, 0.0029, 0.0007; with the faces 0.1 mm past a node the phase of R is up to 3.3° off on all three meshes. **At an angle** (oblique Bloch source, uniform mesh, `phi_deg=0`), TE and TM, the function takes the phase along the slab off and returns the angle of each frequency. Against the complex Airy solution of the same slab at each frequency's own angle, on 1, 0.5 and 0.25 mm meshes, the largest error falls about four times per halving. At 30° (7.4–14 GHz) it ends at 0.0011 for T and 0.0006 for R; at 60° (10.2–11.3 GHz) at 0.0008 for both. `tests/oracle/test_slab_coefficients_at_an_angle.py` holds the 30° case at 1 and 0.5 mm, both signs of the angle, `-x`, and the gradient with respect to εr within 2 %. A frequency at or beyond grazing, every other `phi_deg` and a traced angle are refused. |
| Phase-referenced scattering amplitude for closed-box incidence (`scattering_response`) | **limited** | Returns the complex far-field amplitude F_θ, F_φ from a closed TF/SF box (`run()` or `forward()`) about a primal-node phase reference x0, normalised by the incident field measured at x0 (E_s = E_inc(x0) F e^{−jkR}/R, e^{+jωt}), with the realized direction, polarisation basis, incident vector and cross-polar residual. `jax.jvp` through `forward(eps_override=)` gives dF/dε. Only uniform one-device 3-D meshes are supported. Graded, subgridded, multi-device and 2-D runs are refused. **Diagnostic at 10 GHz only.** For a lossless dielectric sphere (εr = 4, ka = π), F and dF/dε approached the Mie solution on λ₀/30, λ₀/45 and λ₀/60 meshes at normal incidence and at θ = 30°, φ = 20° for s and p polarisation. The two entry points agreed on F for these cuts. On the finest mesh the oblique s-polarised H-cut derivative changed by 1.07% with a 1.5× record, exceeding the 1% settling limit. No pole-based tail estimate was available for this pulse. Accuracy across the 5–15 GHz pulse band and settling of the derivative remain unverified. |
| Magnetic interfaces | **diagonal** | On one device, second-order Yee `run()` and `forward()` with `subpixel_smoothing=True` average `mu_r` at H samples on uniform and graded meshes with concrete geometry and widths. The last volume covering each point wins. Arithmetic means over the transverse primal rectangle combine harmonically along the component's dual width. Nonperiodic walls clip the support. A Box face within about 1.9e-6 of the domain length of a mesh plane, at most 0.0005 of the larger cell beside it, counts as aligned, at every plane alike. Any other layer counts by its thickness; a share below 2⁻³⁰ of a cell or of an H sample's volume is left out. Mesh-aligned Box scenes keep their cell means. Averaging a cut requires every medium volume to be a Box, and concrete `mu_r ≥ 1` in the cut cells and beside them. Metal, sheets and wires do not count. A permeability below 1 or a traced one away from every cut keeps its cell values. Aligned magnetic interfaces keep cell permeability without a notice. Keep every Box, every magnetic body and the mesh widths concrete for magnetic or traced permeability. With `"full_tensor"` only the electric tensor has off-diagonal terms. The Courant check includes normal H at PMC walls. The declaration echo bound includes vacuum and magnetic contrast. The electric-current monitor refuses magnetic samples even when every cell centre is in vacuum. For a 6 mm slab with `eps_r = mu_r = 3` and both faces 0.4 cell beyond mesh planes, peak normal-incidence reflection over nine equally spaced bins from 5 to 8 GHz is bounded by 0.00730, 0.00185 and 0.00047 as the pitch halves from 1 to 0.5 to 0.25 mm. See [magnetic limitations](known_limitations.md#magnetic-interfaces-under-subpixel-smoothing) and `tests/contracts/test_magnetic_smoothing.py`. |
| Subpixel smoothing with scalar poles | **limited** | Fixed uniform or graded float32 mesh. [Limits][pole-limits]. |
| Subpixel smoothing and curved metal | **limited by option** | For cell-centre sampling, the surfaces of a sphere, a wire and a cylinder, its flat ends included, are closed: a sample on them belongs to the body. A cylinder in the plane of a 2-D model is sampled as a `Box`. At a flat face of a `Box`, an axis-aligned imported face or a `Via` layer, the volume starting there takes the sample. For dielectric interfaces, `subpixel_smoothing=True` retains the diagonal of the averaged tensor. `subpixel_smoothing="full_tensor"` also couples field components on uniform and graded single-device meshes. On lossy dielectric faces in models without poles both options set ε and σ of a cut edge from the complex permittivity of its layers at half of `freq_max`, up to a loss tangent of 6.4 there. The edge then returns gradually to the conductivity of its cells, which it has from 12.8 on (see the [known limitation](known_limitations.md#smoothing-does-not-improve-the-loss-of-a-strongly-lossy-curved-body)). Off-diagonal conductivity is omitted. `"full_tensor"` refuses `sigma_override`. A declared dielectric σ can be differentiated with eager `jax.jvp` or `jax.grad` on fixed geometry unless two lossy materials share an edge. For `jax.jit`, `jax.vmap` or `jax.remat`, fix the declaration and use `sigma_override` without `"full_tensor"`. Set an explicit mesh before tracing a material. A volume or DC sheet with conductivity at or above 10⁶ S/m acts as PEC and refuses traced conductivity. A sheet with `surface_impedance_f0=` still uses `sigma_bulk`. **Curved dielectrics, measured on one structure:** a lossless cylinder of εr 38 in free space (diameter 12.83 mm, height 5.62 mm; Mongia et al., IEEE Trans. Microwave Theory Tech. 42(8), 1994) on graded meshes with smallest cells of 0.43, 0.29 and 0.21 mm, against resonances extrapolated from Meep on refined meshes. With `"full_tensor"` on the finest mesh TE01, HEM11, HEM12 and TM01 (Q 31 to 77) lie within 0.10 % of the reference, its uncertainty included, inside a tenth of their bandwidth. HEM21 (Q 337) reads 0.04 % low with an error that falls at second order, so a tenth of its bandwidth (0.03 %) is reached near 0.18 mm by extrapolation. With `True`, TE01 and HEM12 read 0.68 and 0.66 % high and fall at first order, and the two forms of HEM21, one frequency in a round rod, split by 0.09 %; TM01 lies within 0.06 %. Against a uniform mesh with the same cell at the flat faces, grading costs `"full_tensor"` nothing at 0.29 mm; at 0.43 mm TM01 is 0.16 % off instead of 0.08 %, near the cell size where the uniform mesh's error changes sign. With `True` at 0.29 mm HEM11 is 0.05 % off instead of 0.01 %, and one form of HEM21 0.15 % instead of 0.08 %. Use `"full_tensor"` for a curved dielectric of high contrast. **Other checks are mesh trends only:** the graded sphere modes use frequencies extrapolated from rfx runs, and in the uniform sphere extinction comparison with Mie the radius and centre varied with mesh spacing. Curved metal: `conformal_pec=True`, the measured route: on a PEC sphere its radius offset is about 0.2 cell against 0.7 for the staircase over three meshes, falling first order. Against the PEC Mie series (radius 9.1 mm, centre off every mesh node, 8–12 GHz, cells of 0.75, 0.5 and 0.375 mm, 12 to 24 cells across the radius) the sphere's extinction and monostatic backscatter converge at first order at every frequency; the sphere reads 0.185–0.192 cell larger on every mesh, and on the finest mesh the largest error is 0.08 dB in extinction and 0.27 dB in backscatter. The offset is 1.53, 1.03 and 0.79 % of the radius and the backscatter null moves by −0.87, −0.59 and −0.46 %, so, extrapolating the radius offset, resonances lie within 1 % from about 19 cells across the radius; the null is within 1 % already at 12. Where the mesh is nearly tangent to a curved body, the cut-cell areas and lengths differ from the drawn surface (on this sphere up to 0.68 of a face before the stability bound); replacing them with the exact values moves the sphere by at most 0.006 cell in radius and 0.05 dB, too small to resolve by fitting a radius to the computed curves against Mie. An axis-aligned Box takes its exact overlap with each cut cell, edges and corners included, except in a cut cell that a curved PEC body (a sphere, a cylinder, or one continued into the absorber) also reaches within one cell diagonal of its surface: that cell takes the curved body's approximate areas, so a Box edge there is not exact; cells crossed only by a flat face are exact, and in a closed PEC cavity walls off the mesh planes lie within 0.01 cell of the closed form. S-parameters and resonances of curved conformal bodies were not measured against a reference; judge a curved body by at least three refinements (records kept with the project). `subpixel_smoothing="kottke_pec"` is **experimental and not recommended for metal**, and a run that uses it with a PEC volume warns. Measured against the staircase: on a PEC sphere (ka 6, cells of λ/20) its extinction differs from Mie by 20–51 % across 8–11 GHz against 13–14 %, and its scattering depends on the record length. On a strip resonator with an off-grid face it is farther from a node-aligned reference than the staircase on every off-grid case measured. See the known-limitations entries on the Kottke late field and on a metal face resting on an off-grid dielectric. `subpixel_smoothing="full_tensor"` builds the nodes near axis-aligned Boxes, overlapping ones included, from the exact edge-support content, continuous in the face position; next to a sphere, a cylinder or another non-Box shape it blends to the one-plane rule over one cell and keeps that rule within reach of the shape. It refuses a traced permittivity, with a Box in the scene a traced shape coordinate or mesh profile (#2441), and more than eight Boxes meeting one edge support (`tests/unit/geometry/test_full_tensor_box_edge.py`), and also `compute_waveguide_s_matrix`, conformal PEC (`conformal_pec=True`, `"cut_cell_floor"` or conformal domain faces), and an oblique TF/SF along a padded periodic axis, where `True` runs on a uniform mesh. On a graded mesh  `compute_waveguide_s_matrix` refuses every smoothing value. Multi-device and subgridded runs refuse every smoothing value. A later shape whose permittivity repeats an earlier one is painted in declared order with `True`, `"kottke_pec"` and `"full_tensor"`; shapes of one permittivity (and, for `"full_tensor"`, one conductivity) join into one body only when every later-painted shape is more than two cell widths away (`tests/contracts/test_declared_order_smoothing.py`). A Box or `Cylinder` drawn in touching pieces, of one medium or of several, takes the permittivity of the body in one on its side faces and at the cuts (`tests/unit/geometry/test_smoothing_edge_volume.py`). Smoothing reads the declared content along each sample's normal beyond its face, so a dielectric gap thinner than half a cell is seen (`tests/contracts/test_outside_content.py`), and a `Box`, or a `Cylinder` cut cap to cap, with both faces inside one cell's averaging length takes its own thickness as its fill under `True` and `"kottke_pec"` (`tests/contracts/test_thin_planar_body_fill.py`). A thin `Sphere`, a `Cylinder` crossed through its radius, and a run of touching bodies that includes either still take their fill from one face; under `"full_tensor"` every thin non-Box body does, and a `Cylinder` disc 0.3 of a cell thick (εr 4) reads 1.951 on the diagonal where the series average is 1.290, on uniform and graded meshes. Mask-only bodies (a dielectric one is refused, see [Refused inputs](#refused-inputs)) and continued conductor sheets keep the point rule for the outside medium, full-tensor dual-face averages on a curved face use a first-order planar model, and full-tensor spectral bounds include zero-weight portions whose medium just beyond the face can step; none of these three was measured on any structure. Where the flat faces of two dielectric bodies with crossed normals meet inside one cell, each counts by the part it holds. Where the later-declared body ends inside that cell, it is still read by its nearest face, and the permittivity of an edge steps when that face enters the cell (0.29 for εr 4 and 2.2). Automatic differentiation does not see the step. An edge on a Box's own corner line also reads one face under `True`: 5.5 for an εr 10 Box in vacuum with its faces on nodes, where the content of the cell gives 3.25; `"full_tensor"` reads the content. A small dielectric body is over-polarized, with or without smoothing, measured by the TE101 resonance shift it causes in a 20 × 10 × 20 mm PEC cavity against the shift extrapolated from three finer meshes: with smoothing a `Sphere` one cell across 2.4 times, a radius-crossed `Cylinder` half a cell across 3.3 times and one cell across 1.55 times, a `Sphere` 1.33 cells across 1.58 times, and both 1.1–1.3 times at two cells across (without smoothing 2.6, 6.3, 1.6, 1.15 and 1.1–1.25 times), each at one position on uniform meshes; the reference lies 3–4 % above the first-order perturbation closed form. The scattered power goes as the square of the ratio. With smoothing the ratio falls as cells are added; without smoothing the measured values do not approach the reference monotonically. With smoothing, give such a body more cells until the result stops moving; a graded mesh that refines around the body was not measured. A dielectric `Sphere` whose radius is below half the diagonal of the cell holding its centre (0.866 of the cell on a uniform mesh), or a radius-crossed `Cylinder` below half the diagonal of that cell's cross-section (0.707), is refused by name wherever it is placed, which refuses every body above that is under two cells across; preflight warns ("Small dielectric body:") for an admitted one under three cells across (`tests/contracts/test_curved_body_size_refusal.py`). The size rule does not apply on a 2-D grid, to a traced centre or traced cell widths, to a centre outside the grid, or to a PEC body; there a body that reaches no cell is refused as rasterizing to zero cells, so below a cell whether it runs depends on its position. A shape whose bounds are traced along a periodic axis of period L is refused when the midpoint of its declared bounds lies outside [0, L]; shift it by a whole period (the rule also refuses some declarations that would read correctly). A run with nothing traced takes the host build at the same cost; a gradient with respect to a shape coordinate pays a traced build. Measured with one εr 4 Sphere on a 57×48×48-cell grid of 0.1 mm cells (131 k cells): 2.0 s per build with y and z periodic (median of 7; about 1,750 time steps of that grid at 1.14 s per 1,000 steps), 0.62 s with one periodic axis and 0.10 s without periodic axes, plus 1.9–12.4 s of first-call compile; four Spheres with y and z periodic take 26 s per build, 182 s of compile and 9.9 GiB (#2622). |
| Infinite ground plane | **supported** | **Diagnostic**, from one study: three declarations give the same S11, bit for bit: the domain's PEC face, a zero-thickness PEC sheet drawn to the x and y domain edges with air and an absorber below it, and a two-cell PEC slab drawn the same way (an upright PEC disc of 20 mm radius with a 50 Ω wire port in its 1 mm gap, 141 frequencies from 1 to 8 GHz, 1 and 0.5 mm cells, one build on the GPU). A sheet that ends 2 mm before the edges is a finite plate, and its \|S11\| differs by up to 5.1 dB. |
| Port contact at one grid node | **limited** | Metal that touches a wire port tangentially meets it at one node, which adds a series inductance of first order in the cell. For the disc above with a port of 0.066 mm radius, the median offset over 2–6 GHz from the limit at zero cell is 0.39, 0.22 and 0.14 nH at 1, 0.5 and 0.33 mm (**diagnostic**). With the disc's first row widened to the width of its second it is −0.51, −0.25 and −0.18 nH, and the two limits agree within 0.08 nH. Other shapes are not measured. |
| Edges of PEC sheets and resistive films | **supported** | The free edge of a zero-thickness sheet is solved `1/4*sqrt(h_t^2 + h_n^2)` beyond its last node, `h_t` the cell across the edge in the plane of the sheet and `h_n` the cell normal to it: 0.258, 0.280, 0.354 and 0.559 of `h_t` at `h_n/h_t` = 1/4, 1/2, 1 and 2. It holds where the cells above and below the sheet are equal and the two cells on each side of the edge are equal (both within 1 %), checked for `h_n/h_t` from 0.05 to 4 with E along and across the edge, in vacuum and on a dielectric face, at published microstrip (εr 8.875) and fin-line (εr 2.22) dimensions, and against the exact capacitance of a strip grating (within 0.0001 cell at 128 cells per strip). With only two equal cells on each side and one step of 1.3 beyond them the edge lies within 0.0072 cell of the rule, for `h_n/h_t` from 1/4 to 4; where the cells go on growing, within 0.056. Where only the cells along the sheet change, the reports use the rule with the cell just outside the edge and mark it as an estimate (within 0.055 cell at a jump by 2). With unequal cells above and below the sheet no single offset holds, because it depends on the substrate, the mode and the frequency: on a microstrip line 0.29 cell at a ratio of 1.3 and 0.12 at 2. There, and for a sheet that ends on a dielectric face, the reports keep 0.35 cell and say that the rule does not apply; keep the cells above and below a trace equal. A ground plane closer than about two cells of `h_t` moves the edge outward (0.30 to 0.32 cell on a substrate 0.8 cell of `h_t` thick, where the rule gives 0.255), and the reports do not see this. The offset is constant in cells, so the excess length halves with the cell and a resonance it sets converges first order. For example, the S11 minimum of a coax-fed 15 × 12 mm patch near 7.6 GHz moves 74 MHz from 0.3 to 0.15 mm cells on a uniform mesh, and 23 MHz when the nodes at the free edges lie 0.354 cell inside the drawing (**diagnostic**, one study). A resistive film (`sigma_bulk`) follows the same rule at an edge where its current ends, checked up to 35 ohm per square with cells up to 1/30 of the free-space wavelength. Beyond that the reports give the size it covers, while each edge where its current ends is still solved 0.33 to 0.36 cell out with square cells as long as `2π (R / 377 Ω) (h / λ) (e1 + e2)` is at most 0.1 (`R` the sheet resistance, `h` the cell, `e1` and `e2` the relative permittivities on its two sides), about 0.30 at 0.4 and 0.24 at 1.1; measured on strips at normal incidence, 10 to 1000 ohm per square, cells up to 1/75 of the wavelength. A film that its current runs along, or that metal or a port joins on part of an end, conducts over the width it covers. Under a traced permittivity the reports take the rule or 0.35 cell, whichever fits the drawn size better, because a dielectric face at the edge is not visible. `conformal_pec=True` and `conformal_pec="cut_cell_floor"` solve the same edge and refuse a sheet edge off the node lattice; the cut-cell floor's half step lowers the frequencies by its own dispersion (0.26–0.29 % at 1 mm with E parallel in the fin), not by a different edge. The default `snap="strict"` refuses a sheet solved more than 1 % off its drawn size and prints the solved size and the offset used; `fidelity_report` reports both. To solve the drawn size, grade the mesh with `rfx.mesh_edges.edge_aware_profiles`: by default it places the last node 0.35 cell inside the drawn edge, for square cells; with `normal_cell=` it gives every free edge two equal cells on each side and the offset of the rule, and `equal_normal_cells=True` makes the cells above and below each sheet equal (a staircase run: conformal PEC refuses a graded mesh). Tests: `tests/contracts/test_edge_offset_rule.py`, `tests/unit/nonuniform/test_edge_aware_equal_cells.py`. |

Materials in the general baseline are isotropic linear materials, conductive
materials, and the dispersive subsets covered by the applicable validation
tests. Optimization examples are evidence for their named objective only; they
do not validate every result produced by the same simulation.

Microstrip performance depends on the board, mesh and differentiation tape.
The coaxial chain battery's one-port short/open/r25/r100, rung-9 double
records and record-length invariance, pilot, identity, plane and both AD/FD
stages are **stale under C20 (2026-12-10)**: the 40 GHz drive declaration
exceeded the 25.1686 GHz TE11 cutoff and used the legacy layout. Their stored
numbers and verdicts do not establish current support. The two-port thru and
bead in `tests/fixtures/coax_chain_battery/fixture.json` are **diagnostic**.
The C20 ladder compares S at each port's built line impedance on 4 and 6
annulus cells with rfx on 9 cells. Its differences in magnitude and in the
bead's reflection zero measure mesh sensitivity. The bead also has a lossless
TEM comparison at the realized length (`vs_referee_realized`), but all three
bead records lack a settling result. The drift test checks only the four-cell
thru and bead against stored S (`tests/locks/test_coax_chain_battery_drift.py`).
Neither check establishes absolute accuracy for the C20 curves.

The microstrip chain battery (`tests/fixtures/msl_chain_battery/fixture.json`;
each entry's `provenance` names the commit it was measured at) solves a 600 µm
strip with a 12 mm open stub on a 300 µm substrate, on edge-aware graded cells of 100, 50
and 25 µm, with a 40-period record. Its `ladder` block puts the stub notch at
3.698, 3.702 and 3.703 GHz (successive-difference ratio 0.34), keeps every
magnitude outside the notch core within 0.63 dB of the 25 µm curve, and records
a maximum column power of 1.0012, 1.0022 and 1.0028. This **diagnostic** uses
the finest mesh as the reference for magnitude differences only. The notch
frequencies and peak column powers are direct readings. Column power above one
is a measurement error on a passive board. The weekly GPU test repeats only
the 100 µm mesh and checks drift against stored S
(`tests/locks/test_msl_chain_battery_drift.py`). The quarter-wave estimate
omits the open-end extension. The openEMS comparison below uses a different
substrate thickness (254 µm). Neither supplies a reference for this ladder's
notch frequency or transmission curve. The ladder gives no accuracy-based
mesh recommendation. The fixture also records memory and runtime per mesh.
Finer meshes can exceed device memory and reduce throughput.

The absorber measurements in
the archived investigation records characterize CPML as a
line termination and changes to its alpha profile. Lines should end at their
ports (`terminates=`), not in the absorber. Increasing alpha can degrade the
low band; the measured Option B was not adopted.

Current-moment far fields have **limited** evidence for thin planar
boards. Keep all radiating geometry strictly inside the monitor slab.
Its extent, material and boundary restrictions still apply.
The tests in `tests/unit/farfield/test_current_moment_monitor.py`
compare pattern shape within 20 dB of the NTFF peak, directivity and radiated
power with rfx's NTFF box on the same run. They cover a strip dipole at
6, 8 and 10 GHz on a uniform grid and a microstrip-fed patch at 8.5, 9.5
and 10.5 GHz on uniform and z-graded grids. This **diagnostic** checks
agreement between readers. Independent pattern accuracy across mesh
refinements for these radiators remains unverified.

For a single short z-directed current in vacuum, a separate **diagnostic**
compared the broadside-normalised magnitude of Eθ with sin θ at 5, 6, 7
and 8 GHz. At φ = 0.2 radians the error fell at every sampled angle away
from broadside as the cell size decreased from 1.875 to 1.5 to 1 mm.
At 3 mm the smallest slab enclosing the source exceeded the block-size
limit at 7 GHz. The comparison cancels the source amplitude and lacks a
per-direction tail estimate. It establishes neither absolute field accuracy
nor settling.

**Edge-fed patch resonance.** The regression in
`tests/locks/test_patch_edgefed_resonance_harminv.py` checks the signed
offset of the **isolated** patch's TM010 frequency from the Balanis estimate
for the realized grid, with four cells through the substrate. The quoted
openEMS frequency also describes an isolated patch. With its feed the patch
is compared with the same patch on a line that runs into the absorber without
a port: with the microstrip port the resonance lies 1.6 % lower and its Q is
1.4 % lower (limits 2.5 % and 15 %, on one mesh). There is no accuracy verdict for the edge-fed resonance.

Oblique TF/SF validation has an angular limit; near grazing incidence the
injected-wave error is not characterized, and the auxiliary-grid instrument's
reading must not be interpreted as a PML reflection coefficient. See
`tests/unit/sources/test_tfsf_aux_absorber_reflection.py`.

A closed TF/SF box at an angle (`closed_box=True` with `theta_deg`/`phi_deg`)
runs on the uniform mesh with cubic cells, on one device. It carries the Yee
lattice plane wave along the realized direction that `tfsf_incidence()`
reports (**validated** in an empty box at 30° and at (45°, 30°), 1 mm cells,
8–12 GHz, `tests/oracle/test_oblique_closed_box_plane_wave.py`). It differs
from the analytic plane wave by the lattice dispersion only. On 1 mm cells the
wavenumber error is 3.5e-4 to 7.9e-4 at 30° and 9e-5 to 2.1e-4 at
(45°, 30°), below the axis value (7.9e-4 to 1.8e-3). Halving the cell divides
it by 4. The amplitude is 0.1–0.5 % below the normal-incidence box of the same
declaration on 1 mm cells, also falling 4× with half the cell. Cross-polarization
stays below 1e-6, and the scattered-field leak stays at float32 rounding
(`tests/unit/sources/test_tfsf_discrete_plane_wave.py`). The empty-box
check concerns the incident field alone.

For one 120 mm PEC trihedral, the **diagnostic** with an oblique closed
TF/SF box and NTFF compared backscatter on three meshes. The independent
comparison covered only 5 and 15 GHz. No named reference curve or
accuracy bound across the band is available here.
Other scatterers, DFT-plane and flux readings with an oblique box, and
the incident spectrum are outside this check.
`measure_normal_incident_spectrum` refuses an oblique box, so normalize by an
empty-box run.

An outer `jax.jit` retains forward setup arrays in the device cache until
`jax.clear_caches()`. It adds compilation cost and can add iteration overhead;
measured; record kept with the project.
`run(devices=...)` is for capacity first. It divides cells equally along x,
also on graded meshes. Measured speedups depend on the boundary and device
count; the measurement (record kept with the project)
uses a fitted single-device baseline rather than a direct single-device timing
for the large box.

## One-device gradient checks for far fields and flux

A longer record tests whether a derivative still changes as the transient
leaves. These checks cover one material parameter per example. They do
not establish RF accuracy or bound the omitted tail on a surface.

| Output | Uniform | Graded z | What the length check covers |
| --- | --- | --- | --- |
| NTFF complex Eθ and Eφ | Pass | Pass | Each component at (θ, φ) = (1.1, 0.7) radians |
| Radiated power | Pass | Pass | Full-sphere integral of squared far-field magnitude in the optimization objective's spectral normalization |
| Linear directivity | Pass | Pass | 4π times the intensity in that direction divided by the integral, before any frequency average |
| Finite-region flux | Pass | Pass | Signed flux through a 4 mm square on the +x plane |
| `compute_rcs_jax` | Cannot judge | Outside this check | The cube's backscatter derivative missed 1% at 9, 10 and 11 GHz on both extensions |
| `scattering_response` | Cannot judge | Unsupported | The sphere's 10 GHz oblique s-polarized H cut missed 1% on the finest mesh |

The first four rows use an Ez current pulse centred at 30 GHz near a PEC insert in
a 6 mm cube. In float64 `forward()`, vary **a** in εr = 2.25(1 + a)
on eight nodes at a = 0. At 24,000,000,000, 30,000,001,024 and
35,999,997,952 Hz, compare each derivative at 512, 768 and 1152 steps.
Each successive change was below 1% of the shorter derivative's magnitude
in that bin. The largest was 0.219% rounded up. Only uniform flux at
24 GHz had an increasing relative change (0.0132% to 0.0243%).
Preflight warned about thin absorbers, nearby NTFF faces and the lack
of a probe. On the graded grid, z spacing also varied within four cells
of both z absorber faces. A probe alone cannot certify the surface records.

For the low-level uniform cube test, changes in dσ/dεr decreased at
all three frequencies over 220, 330 and 495 steps. At 10 GHz they
were 8.82% and 6.80% of the longer derivative's magnitude. The
corresponding high-level open TF/SF declaration fails preflight
because the transverse material varies. A finite scatterer needs
`closed_box=True` and its own check.

For the sphere, extending the record by 1.5× changed dF/dεr by
0.61%, 0.93% and 1.07% on λ/30, λ/45 and λ/60. Each percentage
uses the largest complex change across angles and components divided
by the shorter record's peak derivative on the cut. Check the
derivative separately even if the field appears stable.

## Design-box gradients, judged per element and bin

`gradient_record_length_witness` compares the gradient from a record with
the one from a record 1.5–2× longer. In each frequency bin it judges every
element against the largest magnitude of its own parameter (floor 1e-3 of
the bin's largest) and the whole vector against its norm, and passes only
if both are within the tolerance. The four design-box cases:

| Case | Records | Worst change, any bin and element | Tolerance | Verdict |
| --- | --- | --- | --- | --- |
| Probe-fed patch showcase (`scripts/showcase/patch_sensitivity.py`): 66 × 78 × 4-cell design box, one bin at 2.356 GHz | 9912 against 14868 steps | 2.10e-4 | 0.05 | Pass |
| Weighted \|H_y\|² on a DFT plane ([`test_g1_g2_g3_g4`](../../tests/unit/autodiff/test_adjoint_farfield.py), `h`), two bins | doubled | 8.9e-9 in float64, 3.4e-6 in float32 | 1e-2 | Pass |
| NTFF quotient, same test, two bins | doubled | 3.8e-8 in float64 | 1e-2 | Pass |
| Log directivity toward θ = 90°, φ = 0 (`maximize_directivity`), same test, two bins | doubled | 2.1e-6 in float32 | 1e-2 | Pass |

Per element, the change read 0.69 to 2.1 times its whole-vector reading
(1.02 times on the patch), so no case that passed as a whole vector fails
per element. Like the far-field checks above, these bound the record-length
sensitivity of these discrete models only, not their RF accuracy. The
patch record is kept with the project.

## Conformal PEC: cut-cell floor opt-in (v2.1)

Diagnostic: material and source gradients on conformal PEC scenes: AD consistent with finite differences on one scene; no record-length gradient check

The default conformal PEC retains its SC-clamped edge lengths and ordinary step.
`run(conformal_pec="cut_cell_floor")` keeps the true free edge lengths and raises
only cut-face areas to `max(sbar, q**2 * max(bounding edge lengths))`.
Declare the step explicitly with `Simulation(..., dt=0.5 * Grid.courant_dt(dx))`
or `dt=0.25 * Grid.courant_dt(dx)`. The ratio is checked against the realized
spacing within relative 1e-9; for 2-D Yee use `Grid.courant_dt(dx, ndim=2)`.
Every other uniform pin, a pin without this opt-in, or the opt-in without a pin
is refused. An explicit `n_steps` remains a count of steps and covers half or
one quarter of the ordinary physical duration.

At q = 0.5, the 9 mm PEC sphere over 8–12 GHz is first order. Its one-radius
offset against Mie is about +0.02 cell, about 1/9 of the default, at twice the
default's steps:

| Cell (mm) | Default offset (cell) | q = 0.5 offset (cell) | q = 0.5 backscatter max error (dB) |
|---|---|---|---|
| 0.75 | +0.19 | +0.0212 | 0.098 |
| 0.5 | +0.18 | +0.0212 | 0.063 |
| 0.375 | +0.20 | +0.0197 | 0.040 |

The convergence-order target (order >= 1.5) was not met.
Source: internal record 20261030-1651-option-b.

At q = 0.25, the offset is about -0.002 cell at 0.5 and 0.375 mm, at the fit's
resolution, about 1/100 of the default; four times the default's steps.
Source: internal record 20261030-1651-floor-f-three-mesh.
No convergence order is claimed here.

Uniform 3-D and 2-D Yee `run()` and uniform waveguide S-matrix device/reference
scans carry the floor. The waveguide calculator takes the same run-level
`conformal_pec="cut_cell_floor"` and explicit `Simulation(dt=...)` declarations.
`forward()`, graded, multi-device, subgridded,
`subpixel_smoothing="kottke_pec"`, and openEMS export refuse the value by name.
`Boundary(conformal=...)` takes no string opt-in. A lumped/wire S-matrix scan (any
lumped port, or two or more wire ports) and a model with Debye or Lorentz materials
and PEC shapes also refuse the value.

## Refused inputs

rfx refuses an input it would not solve, before the first time step, so a model
it cannot solve does not come back as a wrong number. This section lists every
such refusal. Defects that are not refused are in
[known limitations](known_limitations.md).

### Uniform 2-D drive polarization

A drive outside the selected field set would be invisible to the energy
stop. Both `run()` and `forward()` refuse it even with `skip_preflight=True`.
Use Ex, Ey or Hz in TEz and Ez, Hx or Hy in TMz. For a normal TF/SF wave
choose `polarization="ey"` in TEz and `"ez"` in TMz. An Ey tilt toward z
requires 3-D. These restrictions apply when a port is driven, including
when selected by a calculator. Probes can still read the other components.

### Refused by solver path

A model runs on one of these solver paths: `run()` or `forward()` on a uniform
mesh or a graded mesh (`dx_profile` / `dy_profile` / `dz_profile`), on one device
or on several (`run(devices=...)`, `forward(distributed=True)`), and the
calculators that build and run a model themselves. Each cell says what that path
does with the input:

- **supported**: the path solves it;
- **refused**: the path raises before the first time step;
- **falls back**: the path hands the model to another path, with a warning;
- **n/a**: no model with the input reaches the path, or the path returns nothing
  the input would produce;
- **unclassified**: not yet classified (no row carries this today).

A cell can name a part of its column in parentheses: `(run)` or `(forward)` for
the entry point, `(uniform)` or `(graded)` for the mesh, and in the Calculators
column the calculators that refuse. A `*` after a word marks a cell whose
behaviour today contradicts it; the row names the open issue. The Row key is the
row of `tests/contracts/path_disposition.py` the cell words are taken from.

Calculator names: `s_matrix_scan` is the lumped and wire-port S-matrix of
`run(compute_s_params=True)`; `mixed_s_matrix` is `compute_mixed_s_matrix`;
`topology_optimize` is `topology_optimize`; `waveguide_s_matrix` is
`compute_waveguide_s_matrix`; `vmap_sweep_batched` is the batched kernel of
`vmap_material_sweep`; `material_fit` is `differentiable_material_fit`.

Left out of these tables, each for one reason:

- **Subgridded runs** (`add_refinement` on a uniform mesh) are refused by default;
  see the `admission:subgrid-default` row below. Tracker 1465.
- **`compute_coaxial_line_reflection` and `compute_coaxial_two_port`** build their
  own coaxial line and accept no other declared structure.
- **`compute_coax_msl_transition`** is not supported (deprecated); removed after 2.3
  (baseline table above). It refuses dispersive materials, PEC faces, absorbing lids
  and probes as well as the inputs named in its cells.

#### Materials

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| A Kerr (χ³) material, `chi3 != 0` | `_materials/kerr` | supported | refused | refused | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, waveguide_s_matrix, vmap_sweep_batched, material_fit) | Run it with `run()` or `forward()` on a single-device uniform mesh. |

#### Conductors

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| A sheet declared with `add_thin_conductor(..., surface_impedance_f0=...)` | `_thin_conductors/surface_impedance` | supported | supported | supported | refused (mixed_s_matrix, topology_optimize, material_fit) | Use `run()` / `forward()` on one or multiple devices with PEC or CPML; every TF/SF source or `exchange_interval` other than 1 on a uniform mesh, Debye/Lorentz media (row `admission:sheet-dispersion`) and the calculators named refuse it. On both meshes, multi-device `forward(distributed=True, pec_occupancy_override=...)` refuses a surface-impedance sheet before the first step. |

#### Sources and ports

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| A plain source (`add_source`) in a model given to a port calculator | `_ports/source` | supported | supported | supported | refused (mixed_s_matrix, waveguide_s_matrix, material_fit) | Remove the plain source; the calculator drives its own ports. |
| A source with an explicit `amplitude_kind=` in a model given to a port calculator | `_ports/amplitude_kind` | supported | supported | supported | refused (mixed_s_matrix, waveguide_s_matrix, material_fit) | Remove the source; the calculator drives its own ports. |
| A lumped port (`add_port`, impedance > 0) | `_ports/lumped_port` | supported | supported | supported | refused (waveguide_s_matrix) | For an S-matrix use `run(compute_s_params=True)`. |
| A wire port (`add_port(..., extent=...)`) | `_ports/wire_port` | supported | supported | supported | refused (waveguide_s_matrix, material_fit) | For an S-matrix use `run(compute_s_params=True)`. On a multi-device run on either mesh, a wire port with reference planes is refused; run that model on one device. Radius ports use the same model on both meshes with `run(devices=...)` and `forward(distributed=True)`. On one device, uniform or graded, `run()` and `forward()` admit a radius with `subpixel_smoothing=True` or `"full_tensor"` under the edge checks below. In the parallel-plate test with εr 4 throughout the domain, the tolerance for smoothed versus unsmoothed S is 1e-4 of peak unsmoothed S at 8, 11.3 and 14 GHz over 0.65 ns. A homogeneous feed alone gives no such bound when smoothing changes a remote scatterer. The 1 % size check uses per-axis filled extents for separable Boxes with full interior samples or exact dual supports, including disjoint Boxes of one material. Where those extents are unavailable it uses volume-equivalent length with a known volume reference. See `tests/contracts/test_wire_radius_smoothing.py` and `tests/contracts/test_wire_radius_review.py`. |
| A port that is not excited (`excite=False`) | `_ports/passive_port` | supported | supported | supported | refused (waveguide_s_matrix, material_fit) | A passive wire port (`extent=`) on a uniform mesh runs on one device. On a graded multi-device run a passive port carries its load only. |
| A microstrip port (`add_msl_port`) | `_msl_ports/msl_port` | supported | supported | supported | refused (waveguide_s_matrix, material_fit) | On several devices, `run(devices=...)` and `forward(distributed=True)` carry laplace and uniform modes on either mesh. Both meshes carry whole-grid material overrides and probe gradients. Experimental `mode='eigenmode'` requires one device and refuses a switched sheet (`pinned_sheet_layout`) at or behind its feed. `compute_msl_s_matrix(devices=...)` carries S but refuses `eps_override` and checkpoints. |
| A rectangular-waveguide port (`add_waveguide_port`) | `_waveguide_ports/waveguide_port` | supported | supported | refused | refused (mixed_s_matrix, material_fit) | Multi-device `run()` and `forward(distributed=True)` refuse waveguide ports by name on either mesh. Use `compute_waveguide_s_matrix(...)`. |
| A rectangular-waveguide port with several modes (`add_waveguide_port(n_modes>1)`) in `run()` or `forward()` | `_waveguide_ports/n_modes` | refused | refused | refused | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, material_fit; waveguide_s_matrix on a graded mesh) | Use `compute_waveguide_s_matrix(...)` on a uniform mesh: it drives one run per port and mode. Admission refuses the port on both meshes, one device or several (`tests/contracts/test_waveguide_multimode_refused.py`). |
| A coaxial port (`add_coaxial_port`) in `run()` or `forward()` | `_coaxial_ports/coax_port` | supported (experimental) | supported (experimental) | refused | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, waveguide_s_matrix, material_fit) | Experimental coax ports: same-line calculator equality, run()/forward() equality, equality of uniform and graded meshes, bottom-feed, NTFF-leakage, occupancy-gradient and moving-dimension-gradient checks define the validation scope; the antenna-level result against an independent solver is not yet shown. For an antenna you report, check its own NTFF leakage and the gradient against a longer record. One device, one coax port and no other S-port family, on a uniform mesh or on a graded one whose cells are uniform throughout the feed; face top or bottom, float32, three-dimensional second-order Yee, CPML on all six faces, no periodic axis or TF/SF. To short the pin to the shell with a sheet or filament at the reference plane, set `pin_length=0` and name the bridge in `terminates=`. A named sheet or filament across the bore is refused if the pin extends through that plane. The shell needs at least one whole cell from every lateral absorber, enough axial room for the line, and an NTFF box, when declared, containing the whole port. No conformal PEC, subpixel smoothing, eps_override or sigma_override. The port fills its bore with lossless PTFE (eps_r 2.1): leave the bore empty or draw PTFE there. Any other permittivity, a conductivity, a pole, chi3 or mu_r other than 1 there is refused. |
| A Floquet port (`add_floquet_port`) | `_floquet_ports/floquet_port` | supported | refused | refused | refused (mixed_s_matrix, waveguide_s_matrix, material_fit) | Use a uniform mesh on one device. |
| A Floquet port scanned off normal, `scan_theta != 0` | `_floquet_ports/scan_angle` | refused | refused | refused | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, waveguide_s_matrix, material_fit) | Only normal incidence (`scan_theta=0`) is solved. |
| A lumped resistor, inductor or capacitor (`add_lumped_rlc`) | `_lumped_rlc/R` | supported | supported | supported | refused (waveguide_s_matrix, material_fit) | In a closed box on several devices, an element with its own time update has no one-device comparison; see the RLC row above. |
| A series R–L element (`add_lumped_rlc`) | `_lumped_rlc/series_RL` | supported | supported | supported | refused (waveguide_s_matrix, material_fit) | In a closed box on several devices, an element with its own time update has no one-device comparison; see the RLC row above. |
| An open plane wave (`add_tfsf_source`) | `_tfsf/plane_wave` | supported | supported | refused | refused (mixed_s_matrix, waveguide_s_matrix, material_fit) | Default pulse: a differentiated Gaussian for normal incidence, `closed_box=True` and method B; a modulated Gaussian for oblique Bloch, which refuses an explicit differentiated Gaussian. Method B honours pulse and bandwidth; every modulated Gaussian peaks at 5τ. An open plane wave refuses finite transverse structures on both meshes. An array (y and z both declared periodic) runs on the uniform mesh and, at normal incidence, on a mesh graded along x with equal cells across it; there a wave with only one of the two periodic is refused. `tests/oracle/test_loop_array_on_a_graded_mesh.py` compares an array of metal loops on a slab on both meshes over 7–19 GHz and three cell sizes. An open plane wave on multiple devices is refused: use `closed_box=True` on a uniform grid, or one device. Without declared side faces the uniform mesh solves them periodic and the graded mesh CPML (the same field for the structures admitted); declared CPML or walls on an axis the uniform mesh wraps (y and z; Method B: z) are refused there. |
| A plane wave on a finite scatterer (`add_tfsf_source(closed_box=True)`) | `_tfsf/closed_box` | supported | refused | supported (uniform); refused (graded) | refused (mixed_s_matrix, waveguide_s_matrix, material_fit) | Use a uniform mesh. It runs on 1–4 devices through `run()` and `forward(distributed=True)`. Oblique closed-box, Method B, 2-D Bloch, face_record and 5+ devices are refused there by name. |

#### Boundaries

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| A magnetic (PMC) face | `_boundary_spec/pmc_face` | supported | supported | supported | refused (waveguide_s_matrix, vmap_sweep_batched) | The waveguide S-matrix and the batched sweep refuse it; a multi-device run on a uniform mesh refuses it together with a wire port or lumped-port S. A microstrip port centred on the face is solved as the whole strip (declare the full width and impedance); one that reaches the face off its centre is refused, and `compute_mixed_s_matrix` then needs `magnitude_channel='wave'` (`tests/unit/ports/test_msl_port_on_magnetic_wall.py`). A wire port on the face, or on the edge of two such faces, takes the `radius` and the impedance of the whole pin (`tests/unit/ports/test_wire_radius_on_magnetic_wall.py`). An S request that drives a port beside a face on which another port stands is refused, because the face drives its mirror image too (`tests/unit/ports/test_port_beside_magnetic_wall.py`). |
| Conformal PEC (`Boundary(conformal=True)` or `conformal_pec=True`) | `_boundary_spec/conformal` | supported | refused | refused | refused (mixed_s_matrix, topology_optimize, vmap_sweep_batched, material_fit) | Default operands on single-device uniform Yee; optimize() and traced PEC geometry refuse. |
| Conformal PEC together with a lumped or wire-port S-matrix request | `_boundary_spec/conformal_s_matrix` | supported | refused | refused | refused (mixed_s_matrix, topology_optimize, waveguide_s_matrix, vmap_sweep_batched, material_fit) | Default operands on single-device uniform Yee; mixed S-matrices refuse conformal PEC (no comparator yet). |
| A periodic axis | `_periodic_axes/periodic` | supported | supported | refused | refused (waveguide_s_matrix) | Run it on one device. On a graded mesh the cells along the axis may be unequal, the last and the first included; a traced profile along the axis is refused (`tests/unit/boundaries/test_graded_period_shift.py`, `tests/unit/boundaries/test_graded_period_waves.py`). Measured, not judged by a committed test: a published bandpass surface (Al-Joumayly and Behdad, IEEE Trans. Antennas Propag. 57(2), 2009; period 5.8 mm, patch gaps 0.15 and 0.18 mm) on gap cells of 0.015, 0.0075 and 0.005 mm. Against openEMS on the same cells the four band edges at -3 and -10 dB agree within 0.003 %, transmission and reflection within 0.005 dB above -20 dB. The edges rise by 0.09 to 0.14 % and then 0.01 to 0.03 %, and end within 0.5 % of the HFSS curve in the paper. A graded mesh also refuses a plane wave with only one of y and z periodic, and `interface_eps='dual_average'`. |
| `cpml_kappa_max` other than 1 | `_cpml_kappa_max/kappa` | supported | refused | supported (uniform); refused (graded) | — | Leave `cpml_kappa_max=1` on a graded mesh. |

#### Mesh

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| A refined region (`add_refinement`) | `_refinement/slab` | n/a (run); refused (forward) | refused | refused | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, waveguide_s_matrix, vmap_sweep_batched, material_fit) | Use a graded mesh (`dx_profile` / `dy_profile` / `dz_profile`) for local resolution. |
| A graded mesh along x (`dx_profile`) | `_dx_profile/graded` | n/a | supported | n/a (uniform); supported (graded) | refused (mixed_s_matrix, topology_optimize, material_fit) | Use a uniform mesh with the calculators named, or `run()` / `forward()` on the graded model. |
| A graded mesh along y (`dy_profile`) | `_dy_profile/graded` | n/a | supported | n/a (uniform); supported (graded) | refused (mixed_s_matrix, topology_optimize, material_fit) | Use a uniform mesh with the calculators named, or `run()` / `forward()` on the graded model. |
| A graded mesh along z (`dz_profile`) | `_dz_profile/graded` | n/a | supported | n/a (uniform); supported (graded) | refused (mixed_s_matrix, topology_optimize, material_fit) | Use a uniform mesh with the calculators named, or `run()` / `forward()` on the graded model. |
| `interface_eps='dual_average'` | `_interface_eps/dual_average` | refused | supported | refused | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, waveguide_s_matrix, vmap_sweep_batched, material_fit) | It runs on a single-device graded mesh only; elsewhere leave the default. Material cells are now sampled at cell centres on every lane, so it gives the same E-update coefficients as the default `sampled`. |

#### Observers

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| A frequency-domain plane (`add_dft_plane_probe`) | `_dft_planes/dft_plane` | supported | supported | supported | — | The joined record is returned on every device, so the record must fit on one device. |
| Stored energy and Ohmic loss (`add_energy_windows`) | `_energy_windows/energy` | supported | supported | refused | refused (topology_optimize) | Use fixed-step, single-device `run()` or `forward()`. Uniform meshes support 3-D, TMz and TEz. Graded meshes support 3-D. Use staircase PEC or CPML and second-order Yee updates. See the restrictions below. |
| A flux monitor (`add_flux_monitor`) | `_flux_monitors/flux` | supported | supported | supported | — | The joined record is returned on every device, so the record must fit on one device. |
| A far-field box (`add_ntff_box`) | `_ntff/ntff_box` | supported | supported | supported | — | The joined record is returned on every device, so the record must fit on one device. |
| An NTFF tail witness (`add_ntff_box(..., witness=...)`) | `_ntff_witness/tail` | supported (run); refused (forward) | supported (run); refused (forward) | supported (run); refused (forward) | refused (topology_optimize) | Use a fixed-length `run()` with concrete inputs in one process. See [NTFF model-tail witness](#ntff-model-tail-witness) for source and output limits. |
| A current-moment monitor (`add_current_moment_monitor`) | `_current_moments/block_moments` | supported | supported | supported | refused (vmap_sweep_batched) | The batched `vmap_material_sweep` refuses it. The joined record is returned on every device, so the record must fit on one device. |

`sim.add_energy_windows("periods", [(10, 30, None)], loss=("film", "thin_conductor[0]"))`
sums steps 10 through 29. Supply one finite real weight per step in place of
`None` for a weighted sum. Windows can overlap the source and one another.
`result.energy_windows["periods"].stored` gives one sum of interior energy
in joules per window at integer steps. Each `.loss[label]` gives an array
of shape `(n_windows, 3)` in watts, sampled at the intervening half steps
in Ex, Ey, Ez order. Use `loss=()` for stored energy alone. A loss label
names a placed conductive material, or a DC film or a
`surface_impedance_f0` sheet by its zero-based `add_thin_conductor` index.
Names must be unique and unambiguous. The edges of a `surface_impedance_f0`
sheet store energy with the permittivity their update has, which is larger
than the material's when the sheet conducts well, so that the change of
stored energy equals the loss.

The observer refuses early stopping, empty or PEC loss regions, loss in an
absorber pad, PMC faces, wall loss, Debye
and Lorentz poles, Kerr media, lumped RLC, smoothing, conformal PEC,
fourth-order stencils, Bloch incidence, subgrids and adjoint gradients.
In `forward()`, omit `eps_override`, `sigma_override`, `mu_r_override`,
`design_box`, `pec_mask_override`, `pec_occupancy_override` and
`design_occupancy_override`. Loss labels are refused with coaxial ports,
whose stamps clear and trim conductivity; stored energy alone is measured
with them. A lumped load on a label's cell is not counted as the label's
loss. A label whose conductivity is otherwise changed on a cell without a
lumped load is refused.

#### Run settings

| Input | Row key | Uniform | Graded | Multi-device | Calculators | What to do instead |
|---|---|---|---|---|---|---|
| `precision='mixed'`; `precision='float64'` on a multi-device or subgridded run (a single-device graded mesh carries float64) | `_precision` | supported | refused | refused | refused (vmap_sweep_batched, material_fit) | Use `precision='float32'` (the default), or `'float64'` on one device. |
| `stencil_order=4` | `_stencil_order` | supported | refused | refused | refused (waveguide_s_matrix, vmap_sweep_batched, material_fit) | Use the default second-order stencil off the single-device uniform mesh. |
| A 2-D model, `mode='2d_tmz'` or `'2d_tez'` | `_mode` | supported | refused | refused | — | Build the 2-D problem as a thin 3-D box (`mode='3d'`). |
| A time step given as `dt=` | `_dt_pin` | refused | supported | refused (uniform); supported (graded) | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, vmap_sweep_batched, material_fit); carried by waveguide_s_matrix with a graded profile | Leave `dt=` out on a uniform mesh, single-device or multi-device, and with the calculators named; they take the step from the mesh. The exception is `conformal_pec="cut_cell_floor"` on `run()` or `compute_waveguide_s_matrix` on a uniform mesh, in the refused combinations below. |
| `dt_min_cell=` | `_dt_min_cell` | refused | supported | refused (uniform); supported (graded) | refused (s_matrix_scan, mixed_s_matrix, topology_optimize, vmap_sweep_batched, material_fit); carried by waveguide_s_matrix with a graded profile | Leave `dt_min_cell=` out on a uniform multi-device run and with the calculators named. |

### Refused combinations

Each row is a combination of inputs that `run()`, `forward()` or the named
calculator refuses before the first time step. The fourth column is what the
error message tells you to do; the last names the test that pins the refusal.

The first five rows apply to `run()` and `forward()` with `subpixel_smoothing=True` and scalar poles.
Fix material values, coordinates, cell widths and time step. Each visible pole material needs a physical
cell centre after overlaps. End Lorentz and Drude bodies at the domain face. See the
[limits on strong conductivity and mixtures across a cut][pole-limits] before placing layers in contact.

[pole-limits]: known_limitations.md#subpixel-smoothing-with-dispersive-materials

| Input | Row key | Where | What to do instead | Pinned by |
|---|---|---|---|---|
|Traced poles|`admission:poles`|Yee|Use constants|`tests/contracts/test_smoothing_with_poles.py::test_review_tiny_pole`|
|No pole cell|`admission:pole-cell`|Yee|Refine|`tests/contracts/test_smoothing_with_poles.py::test_review_cell_owner`|
|Pad Lorentz/Drude|`admission:pole-pad`|Yee|Trim|`tests/contracts/test_smoothing_with_poles.py::test_edge_pad_overdraw`|
|Strong loss|`admission:loss`|Yee|Separate|`tests/contracts/test_smoothing_with_poles.py::test_strong_conductivity`|
|Cut mixtures|`admission:pole-cut`|Yee|Align faces|`tests/contracts/test_smoothing_with_poles.py::test_cut_refusal`|
| A surface-impedance sheet (`add_thin_conductor(..., surface_impedance_f0=...)`) together with a Debye or Lorentz medium: the sheet update would override the medium's pole update at the sheet's edges | `admission:sheet-dispersion` | `admit()`, before the first step, for every Simulation-level entry: `run()`, `forward()`, `run(devices=...)`, `forward(distributed=True)`, the lumped/wire S scan (also with `devices=`), `compute_msl_s_matrix` and `compute_waveguide_s_matrix`, uniform and graded; the mixed S calculator, `optimize`, `topology_optimize` and the material fit refuse every f0 sheet earlier. Not refused: the low-level loops (`rfx.run`, `run_until_decay`, `run_nonuniform`), whose operands the caller gives | Remove the dispersive material or the f0 sheet. | `tests/contracts/test_sheet_dispersion_every_entry.py::test_sheet_dispersion_refused_at_every_entry`, `::test_sheet_dispersion_refused_by_earlier_sheet_refusal`, `tests/unit/materials/test_sheet_impedance.py::test_g9_dispersive_overlap_refuses_uniform_and_nu` |
| `exchange_interval` other than the integer 1 | `arg:exchange_interval` | `run(devices=...)`, `forward(distributed=True)` | Use `exchange_interval=1` (each skipped exchange updates seam cells from stale values and the field grows in a lossless box). | `tests/unit/runners/test_distributed.py::TestExchangeInterval::test_interval_refused` |
| `jax.jit` (or `lax.scan` / `jax.checkpoint`) enclosing a multi-device run on GPUs, with CUDA command buffers on. CPU multi-device runs are not refused. | `admission:multi-device-outer-jit` | `run(devices=...)`, `forward(distributed=True)` and `jax.grad` of them | Call the run, and `jax.grad` of it, without `jax.jit` (the runner compiles its own time loop), or start the process with `XLA_FLAGS=--xla_gpu_enable_command_buffer=` set before importing jax. | `tests/contracts/test_multi_device_outer_jit_refusal.py::test_T1_outer_jit_refused`, `::test_T1_source_amplitude_refused` |
| A Drude or Lorentz medium above its own time-step limit, including Debye poles in the same cells (#1934). | `admission:pole-time-step` | model assembly and prebuilt-coefficient run setup; traced inputs retain the local cell budget | The check uses the smallest limit across failing material and pole combinations. Prebuilt coefficients use the same high-wall permeability as the magnetic update. On a graded mesh, set `dt` at or below the reported limit, or raise `eps_inf`. If no stable step is found, refine the mesh or raise `eps_inf`. Uniform mesh: use finer cells, or declare a `dx_profile`/`dy_profile`/`dz_profile` so that `dt=` can be passed, or raise `eps_inf`. | `tests/unit/materials/test_pole_stability_admission.py::test_medium_above_the_limit_is_refused_with_the_stable_step`, `::test_forward_refuses_the_same_medium`, `tests/unit/runners/test_prebuilt_pole_admission.py::test_prebuilt_lorentz_is_judged` |
| A Drude or Lorentz medium given as prebuilt coefficients to the low-level `run()`, varying along a periodic axis with an even number of cells (#1934): the edge means there do not determine the cell values, so the time-step limit cannot be judged. | `admission:pole-time-step-even-periodic` | low-level `run()` with prebuilt Lorentz coefficients | The message names the cause only. Build the medium through `add_material` (judged at assembly), or use an odd cell count along that axis. | `tests/unit/runners/test_prebuilt_pole_admission.py::test_even_periodic_prebuilt_stable_medium_refuses_by_name` |
| A PEC `PolylineWire` of positive radius below half a cell but outside the thin-wire range, with traced radius or local cell sizes, a transverse neighbour ratio above 2, a short axial end cell, successive vertices on one mesh node, legs on both sides of half a cell, or separate runs less than two cells apart unless they meet or share a feed. The spacing rule includes a zero-radius neighbour when either filament has a physical radius. A corrected wire also refuses `pec_mask_override` and every `pec_occupancy_override` model. | `admission:pec-wire-radius` | every path | For mean transverse widths u and v, let d be the smaller mean. Use `0.005 d ≤ a ≤ exp(−γ) sqrt(u² + v²) / 4` and `a < 0.5 d`. The upper bound is the smaller of the lattice radius and half the smaller mean, with equality at half the mean classified as a volume. On 1 × 4 mm cells the filament radius must be below 500 µm. For a larger wire, use transverse cells at least about 5.04 radii wide or refine to at least half a cell of radius on every leg for a volume. Use static local dimensions and declare metal contacts as geometry. The part of a wire that lies in or on other metal is that metal, and its radius has no effect there. Each axial cell at a free end must span at least half the widest transverse cell. Use second-order 3-D Yee without ADI, subgridding, conformal metal or tensor coupling on a corrected edge. `radius=0` keeps the lattice filament and accepts both overrides. | `tests/unit/ports/test_pec_filament_radius.py::test_radius_below_range_refuses_before_scan`, `tests/oracle/test_thin_wire.py::test_legs_on_both_sides_of_half_a_cell`, `::test_neighbour_jump`, `::test_disjoint_wires`, `tests/contracts/test_thin_wire_paths.py::test_unsupported_update` |
| An `OrientedBox` with conformal PEC (`conformal_pec=True`, or a `Boundary(..., conformal=True)` face that turns it on) or with `subpixel_smoothing` in any mode, uniform or graded mesh; an `OrientedBox` given to `add_thin_conductor` | `admission:oriented-box-operators` | `run()`, `forward()`, `add_thin_conductor` | Leave conformal PEC and smoothing off: the rotated body is solved as the cells whose centres fall inside it. Or draw it axis-aligned as a `Box`, which both operators take. | `tests/unit/geometry/test_oriented_box.py::test_public_runner_refuses_unimplemented_geometry_operator_before_stepping`, `::test_sheet_conversion_refuses_every_thin_conductor_mode` |
| A wire-port `radius` above 0.2 times the transverse cell, axial grading across the port, or a path other than second-order 3-D Yee. With subpixel smoothing: a stamped E edge (the pin's edges and their four parallel neighbours) whose smoothed permittivity differs from the plain edge mean by more than 4 float32 ULP of that mean (the plain operand is rebuilt by subtracting rounded lumped stamps from the cell total and can lose precision), a nonzero incoming `"full_tensor"` cross coefficient at either endpoint of an active stamped edge, an H edge around the pin whose averaged permeability differs from the plain mean by more than 4 float32 ULP even at zero radius correction, `"kottke_pec"`, conformal PEC, or a traced permittivity | `admission:wire-port-radius` | `run()` / `forward()` of a model with `add_port(..., extent=..., radius=...)` | Use second-order Yee `run()`/`forward()`, or resolve the pin geometrically (a coax feed or a volume wire). With smoothing, move the pin at least one averaging cell from every dielectric or magnetic face and use `subpixel_smoothing=True` or `"full_tensor"` without conformal PEC, or declare `radius=None`, or turn smoothing off. | `tests/unit/ports/test_wire_port_radius.py::test_radius_requires_extent_and_resolved_pin_above_bound`, `::test_radius_refuses_axial_grading_before_step`, `tests/contracts/test_wire_radius_smoothing.py::test_smoothed_face_on_the_stencil_is_refused`, `::test_full_tensor_coupling_on_the_stencil_is_refused`, `::test_kottke_pec_with_a_radius_is_refused`, `::test_conformal_pec_with_a_radius_is_refused`, `::test_traced_permittivity_with_a_radius_is_refused` |
| `reference_plane_cells` in a `forward()` model on a graded mesh, on several devices, with `ringdown=`, or beside a one-cell lumped port | `admission:wire-refplane-forward` | `forward()` | Use one device, a uniform mesh, wire ports only and no `ringdown=`, or remove the option. | `tests/contracts/test_wire_reference_plane_entries.py::test_forward_refuses_before_time_loop` |
| `reference_plane_cells` on some but not all wire ports of an S solve, or on the only wire port of one | `admission:wire-refplane-partial` | `run()` and `forward()` with an S solve on a uniform mesh, `compute_lumped_wire_s_matrix_via_scan` | Set it on every wire port, two or more, or on none. | `tests/contracts/test_wire_reference_plane_entries.py::test_run_partial_optin_refuses_before_time_loop`, `::test_run_one_wire_optin_refuses_before_time_loop`, `::test_forward_partial_optin_refuses_before_time_loop`, `::test_forward_one_wire_optin_refuses_before_dispatch`, `::test_driver_partial_optin_refuses_before_time_loop`, `::test_driver_one_wire_optin_refuses_before_time_loop` |
| A line that is not the same from a port to the plane its waves are carried over: a lumped element, another port or feed, another material (its Debye and Lorentz poles included), film, sheet, metal or conductor occupancy, between a wire port and its plane at 2N cells (`reference_plane_cells=N`), or between a microstrip feed and its first probe, within two gap heights of the strip | `admission:port-span` | `run()` and `forward()` with an S solve on a uniform mesh, `compute_lumped_wire_s_matrix_via_scan`, `compute_msl_s_matrix`, `compute_mixed_s_matrix` | The message names the part and its place. Move the port or the part, so that the line up to the planes is uniform. A piece of strip with its own `add_wall_loss` in front of a wire port is not seen. | `tests/contracts/test_port_span.py::test_a_part_before_the_first_microstrip_probe_is_refused_by_name`, `::test_a_part_before_the_planes_of_a_wire_port_is_refused_by_name` |
| `solver="adi"` | No row ID (`ValueError`) | `Simulation(...)` | Use the default Yee solver. | `tests/contracts/test_adi_removed.py` |
| `add_refinement(...)` (subgridded run) with the default `validation="production"` | `admission:subgrid-default` | `run()`, `forward()`, S-matrix calculators | Use a graded mesh (`dx`/`dy`/`dz` profiles) for local resolution. Only `run()` on a uniform mesh runs it, with a warning, when you pass `validation="research"`; `forward()` and the calculators refuse a refinement whatever `validation` says. | `tests/contracts/test_subgrid_requires_experimental.py::test_default_refused_before_runner`, `::test_default_refinement_refuses_s_solve`, `tests/unit/nonuniform/test_refinement_refused_on_graded_mesh.py::test_uniform_forward_refuses`, `::test_uniform_waveguide_s_matrix_refuses`, `::test_lumped_wire_scan_driver_refuses` |
| A full-aperture waveguide port with a declared non-PEC transverse face, uniform mesh | `admission:waveguide-faces-uniform` | `run()`, `forward()`, `compute_waveguide_s_matrix`, also with `skip_preflight=True` | Declare the `boundary=` the message prints: PEC on the transverse faces, the absorber on the port axis. | `tests/contracts/test_waveguide_boundary_admission.py::test_explicit_absorber_is_refused_at_dispatch`, `::test_waveguide_matrix_refuses_transverse_absorbers` |
| A non-uniform grid (`NonUniformGrid`, flat profiles included) passed to a low-level uniform-grid entry: `rfx.run`, `rfx.run_until_decay`, the waveguide extractors in `rfx.measurement.waveguide_s`, `extract_s_matrix` and `extract_s_matrix_wire`; they step the scalar `dx`, and on a z-graded grid with a conductor the run diverged | `admission:uniform-loop-graded-grid` | the uniform Yee loop's setup and the eager S-parameter loop, before any field step | `rfx.run_nonuniform` for a fixed number of steps or `rfx.nonuniform.run_nonuniform_until_decay` to stop on decay, or declare the model on a `Simulation`, which dispatches a non-uniform mesh to the graded update. | `tests/unit/runners/test_uniform_loop_refuses_graded_grid.py::test_direct_loops_refuse_a_graded_grid`, `::test_waveguide_extractors_refuse_a_graded_grid`, `::test_eager_s_extractors_refuse_a_graded_grid` |
| A uniform `Grid` passed to a low-level graded entry: `rfx.run_nonuniform` or `rfx.nonuniform.run_nonuniform_until_decay`; they failed in their setup with an `AttributeError` on a missing per-cell width | `admission:graded-loop-uniform-grid` | both entries, before any setup | `rfx.run` or `rfx.run_until_decay`, or declare the model on a `Simulation`, which dispatches a uniform mesh to the uniform update. | `tests/unit/runners/test_graded_loop_refuses_uniform_grid.py::test_graded_entries_refuse_a_uniform_grid` |
| A full-aperture waveguide port on a graded mesh with `boundary` omitted | `admission:waveguide-faces-graded` | `run()`, `forward()`, multi-device runs, `compute_waveguide_s_matrix` | Declare the walls, e.g. `boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}` for an x-directed guide. | `tests/contracts/test_graded_guide_default.py::test_default_graded_refuses_before_field_step` |
| A waveguide port in a model with a PMC face | `admission:waveguide-pmc` | `run()`, `compute_waveguide_s_matrix` | Use a full PEC-walled guide (the aperture mode solver has PEC walls only). | `tests/unit/sparams/test_pmc_waveguide_refusal.py::test_pmc_waveguide_mode_solver_refuses` |
| `eps_override` together with `subpixel_smoothing`. Pending for 2.0 — tracker 1524. | `admission:waveguide-override-smoothing` | `compute_waveguide_s_matrix` | Declare the permittivity as a material instead of `eps_override`, or switch smoothing off. | `tests/unit/sparams/test_waveguide_override_with_smoothing_refused.py::test_eps_override_with_smoothing_is_refused_before_the_solve`, `::test_graded_override_refuses_smoothing` |
| A waveguide port section (from the H-correction cell through the source and reference planes, over the aperture) whose realized εr or μr differs from cell to cell: a partial fill or an interface inside the section | `admission:waveguide-section-partial` | `run()`, `forward()`, `compute_waveguide_s_matrix`, uniform and graded mesh | Start the material beyond the port's reference plane, or fill the section wall to wall with one lossless, isotropic, non-dispersive medium. | `tests/unit/sparams/test_waveguide_section_medium.py::test_interface_between_source_and_reference_refused`, `::test_segment_extents` |
| A lossy waveguide port section: material conductivity, per-component conductivity or a concrete `sigma_override` there | `admission:waveguide-section-lossy` | `run()`, `forward()`, `compute_waveguide_s_matrix`, uniform and graded mesh | Start the material beyond the port's reference plane, or fill the section wall to wall with one lossless, isotropic, non-dispersive medium. | `tests/unit/sparams/test_waveguide_section_medium.py::test_other_operands`, `::test_per_component_conductivity_refused`, `::test_override_refused`, `::test_section_material_refused` |
| A dispersive or nonlinear waveguide port section: Debye or Lorentz poles or a Kerr χ³ there | `admission:waveguide-section-dispersive` | `run()`, `forward()`, `compute_waveguide_s_matrix`, uniform and graded mesh | Start the material beyond the port's reference plane, or fill the section wall to wall with one lossless, isotropic, non-dispersive medium. | `tests/unit/sparams/test_waveguide_section_medium.py::test_other_operands`, `::test_section_material_refused` |
| An anisotropic waveguide port section: per-component `eps_r` or `mu_r`, or an explicit tensor permittivity that is not the section's one scalar medium | `admission:waveguide-section-anisotropic` | `run()`, `forward()`, `compute_waveguide_s_matrix`, uniform and graded mesh | Start the material beyond the port's reference plane, or fill the section wall to wall with one lossless, isotropic, non-dispersive medium. | `tests/unit/sparams/test_waveguide_section_medium.py::test_per_component_permittivity_refused_by_name`, `::test_conformal_geometry_factor_does_not_hide_material_anisotropy`, `::test_smoothed_section_refused` |
| A PEC volume in a waveguide port section, or a `forward(design_box=...)` whose update window reaches the section | `admission:waveguide-section-pec-design-box` | `run()`, `forward()`, `compute_waveguide_s_matrix`, uniform and graded mesh | Move the metal or the design box beyond the port's reference plane. | `tests/unit/sparams/test_waveguide_section_medium.py::test_segment_extents`, `::test_design_box_window`, `::test_section_material_refused` |
| A thin element in a waveguide port section: PEC sheet/wire edges, surface impedance, conductive film, lumped RLC, wire permeability or a pinned sheet | `admission:waveguide-section-thin-element` | `run()`, `forward()`, `compute_waveguide_s_matrix`, uniform and graded mesh, also with `skip_preflight=True`; preflight reads PEC sheet/wire edges and film leaves, while setup judges sheet impedance and lumped RLC | Draw the element beyond the reference plane. Tangential PEC edges on the aperture walls remain admitted. | `tests/unit/preflight/test_waveguide_port_section_thin_elements.py::test_inside_refused`, `::test_other_entries_refuse`, `::test_graded_run_refuses_section_rlc` |
| A waveguide aperture with a bare edge | `admission:waveguide_aperture_conductors` | refused on `run()`, `forward()` and `compute_waveguide_s_matrix`, on both meshes. On multiple devices the waveguide-port refusal comes before this one. | Every aperture edge must lie on realized PEC. Draw PEC walls on the aperture edges, or make the domain cross-section equal to the aperture with PEC transverse faces. | `tests/contracts/test_waveguide_aperture_conductors.py::test_f3_one_bare_absorbing_edge_refuses_before_solve`, `::test_f1b_remote_pec_face_does_not_close_a_bare_aperture` |
| A waveguide port in the same model as lumped, wire or passive ports, a point source (`add_source`) or a TF/SF source, wherever they sit | `admission:waveguide-mixed-sources` | `run()` and `forward()`, uniform and graded mesh (`compute_waveguide_s_matrix` and `compute_mixed_s_matrix` refuse it by their own checks; the multi-device lanes refuse waveguide ports) | Solve the waveguide port in a model of its own, and the lumped or wire ports in another. | `tests/contracts/test_waveguide_mixed_admission.py::test_mixed_refused_before_fields`, `::test_distributed_mixed_guide_refuses_before_fields`, `::test_graded_waveguide_matrix_refuses_mixed_drives`, `tests/contracts/test_all_passive_s_refused.py::test_graded_waveguide_illumination_with_passive_wire_refuses`, `tests/contracts/test_run_forward_one_pipeline.py::test_waveguide_soft_source_refused_before_step`, `tests/unit/ports/test_waveguide_dg_refused.py::test_mixed_calculator_already_refuses_waveguides` |
| Two or more driven waveguide ports in one record | `admission:waveguide-several-ports` | `run()` and `forward()`, uniform and graded mesh | Set all but one amplitude to a concrete zero for one column. A traced amplitude counts as driven. For a full matrix use nonzero amplitudes and `compute_waveguide_s_matrix(...)`, which drives one port per run. | `tests/contracts/test_waveguide_multiport_one_record_refusal.py::test_two_ports_refused_before_loop` |
| A traced override that puts another medium at a probe used for wave separation, or, inside `jax.jit` or `jax.checkpoint`, whose medium over a waveguide port section is not the drawn one | `admission:waveguide-section-traced` | `forward()` and `jax.grad` / `jax.jit` of it | Draw the medium of the run over the port, or take the derivative outside the compiled call. The derivative by any cell of the section is available. | `tests/unit/sparams/test_waveguide_section_medium.py::test_traced_override_retains_callback`, `::test_traced_override_at_probe_plane_refused`, `::test_grad_refuses_traced_section_override` |
| A multimode waveguide port (`n_modes > 1`) in a filled section | `admission:waveguide-multimode-fill` | `compute_waveguide_s_matrix` on a uniform mesh (`run()` and `forward()` refuse a port with several modes before it, and the graded mesh refuses one in `compute_waveguide_s_matrix`) | Use a single-mode port in the fill, or start the fill beyond the reference plane. | `tests/unit/sparams/test_waveguide_section_medium.py::test_profiles_and_multimode`, `::test_filled_multimode_refused_before_section` |
| `normalize=True` or `"flux"` with waveguide ports in different media, or `port_reference_sims` whose port resolves another medium than the device's port | `admission:waveguide-unequal-media-normalized` | `compute_waveguide_s_matrix` | Use `normalize=False` (power-wave renormalization between the media), or reference guides filled like the device's ports. | `tests/unit/sparams/test_waveguide_section_medium.py::test_unequal_normalized_media_refused`, `::test_vacuum_reference_sim_for_filled_ports_refused` |
| A single-port `run()` whose probe plane lies in another medium than the port's section: its S21 raises, S11 returns | `admission:waveguide-probe-medium` | `run()` | Move the probe plane into the port's medium, or read S11 only. | `tests/unit/sparams/test_waveguide_section_medium.py::test_probe_medium_refuses_s21_only` |
| A TF/SF plane wave whose absorbing transverse faces see structure that varies along that axis, on the uniform or the graded mesh at normal incidence and on the uniform mesh at oblique Bloch incidence (the tilt axis; Method B keeps its absorbing tilt-axis faces), including a finite block given to `forward()` as an override or a design box; a transverse wall pair that does not suit the polarization or mixes a PMC face with an absorber | `admission:plane-wave-faces` | `run()`, `forward()`, also with `skip_preflight=True` | Uniform mesh: declare the axis periodic to solve an array, or use `closed_box=True` for a finite scatterer (at oblique incidence `add_tfsf_source(closed_box=True, theta_deg=…, phi_deg=…, polarization='s' or 'p')` in 3-D with CPML on all six faces). Graded mesh: declare y and z both periodic to solve an array; run a finite scatterer on the uniform mesh. | `tests/contracts/test_tfsf_boundary_admission.py::test_finite_box_is_refused`, `::test_inadmissible_electric_wall_is_refused`, `::test_oblique_tilt_finite_box_refuses`, `::test_oblique_padded_period_bar_refuses`, `tests/contracts/test_plane_wave_admission_both_meshes.py::test_finite_cube_refused`, `::test_finite_forward_override_refused` |
| A soft source on an edge the grid realizes as PEC (inside a PEC volume, on a sheet or wire, or an H source whose whole curl loop is PEC) | `admission:source-on-pec` | uniform, graded and multi-device runs, also with `skip_preflight=True` | Move the source off the conductor, or use a port. | `tests/contracts/path_equivalence/test_source_on_pec.py::test_dead_e_source_refused` |
| A soft source or one-cell lumped port whose E edge lies tangential in a declared PEC wall face; a wire port lying entirely in such a wall | `admission:source-on-pec-wall` | every path | Move it at least one cell inside the domain, off the wall. | `tests/contracts/test_source_on_pec_wall.py::test_b3_soft_wall`, `::test_b3_port_wall` |
| A lumped/wire S-matrix request on a model that also has a plain source (`add_source`, `add_polarized_source`) or a 0-ohm port | `admission:plain-source-s-request` | `run(compute_s_params=...)`, `run(devices=...)`, `compute_lumped_wire_s_matrix_via_scan`, `forward(port_s11_freqs=...)` | Remove the plain source, or drop the S request: `run(compute_s_params=False)` returns the raw port waves with the source included, `forward()` without `port_s11_freqs` the fields and probe records. | `tests/unit/sparams/test_plain_source_refusal.py::test_plain_source_s_request_refused`, `::test_plain_source_with_port_s_refused`, `::test_forward_port_s11_with_plain_source_refused` |
| A PEC sheet, a Box surface-impedance (`surface_impedance_f0=`) sheet, or a Box resistive film of up to 35 ohm per square with cells up to 1/30 wavelength, solved more than 1 % off its drawing (preflight error `sheet_effective_size`); a round or slanted outline only gets a warning | `admission:sheet-size` | `run()`, `forward()`, `compute_coax_msl_transition` | Build the in-plane profiles with `rfx.mesh_edges.edge_aware_profiles`, with `normal_cell=` where the cells are not square, or pass `Simulation(..., snap="declared")` to accept the difference as a warning. | `tests/contracts/test_sheet_size_verdict.py::test_strict_refuses_inset_and_on_node_sheets`, `::test_coax_msl_sheet_verdict_before_runner`, `tests/contracts/test_f0_solved_edge.py::test_f0_and_pec_share_solved_spans_and_one_verdict` |
| Conformal PEC cut-cell floor (`conformal_pec="cut_cell_floor"`) outside its two carriers, or without its time step | `admission:cut-cell-floor` | supported only on `run()` on a uniform Yee mesh, one device, and on `compute_waveguide_s_matrix` on a uniform mesh. Refused on `forward()`, graded, multi-device, subgridded and `subpixel_smoothing="kottke_pec"`. | Pin `dt=` to q=0.5 or 0.25 of the Courant step on a carrier; see [measured offsets and limits](#conformal-pec-cut-cell-floor-opt-in-v21). | `tests/unit/runners/test_kottke_conformal_refusal.py::test_cut_cell_floor_admission_paths`, `::test_floor_requires_uniform_carrier_and_pin` |
| A cavity between adjacent parallel PEC faces (two sheets, a sheet and a PEC `Box` face, or two `Box` faces) solved more than 1 % off its drawn spacing (preflight error `sheet_cavity_spacing`); a non-Box volume and the domain's own PEC wall are not checked, and faces drawn touching but a float round-off apart count as touching | `admission:cavity-spacing` | `run()`, `forward()` under the default `snap="strict"` | Put both faces on mesh nodes: a cell size that divides the heights, or `rfx.mesh_edges.edge_aware_profiles(domain, dx, sheets=[...], solids=[...], axes="xyz")` with the PEC Boxes in `solids`; a smaller `dx` when the gap cannot hold the profile's ramps. `Simulation(..., snap="declared")` accepts the solved spacing with a warning. | `tests/contracts/test_sheet_cavity_spacing.py::test_strict_refuses_spacing_before_runner`, `::test_sheet_box_spacing_boundary`, `::test_box_box_off_node_refuses`, `::test_box_faces_one_ulp_apart_are_touching` |
| A domain length between two PEC or PMC walls, on an axis without a `dx`/`dy`/`dz` profile, solved more than 1 % off its declared length (the wall axis is solved at the nearest whole number of cells, `round(L/dx)`, on the uniform and the graded mesh); or a uniform TF/SF wrapped transverse periodic axis without a profile solved more than 1 % off its declared length | `admission:wall-axis` | `run()`, `forward()`, `compute_waveguide_s_matrix`, `compute_mixed_s_matrix`, `compute_msl_s_matrix`, the lumped-wire S-matrix scan (under the default `snap="strict"` for wall axes; including `snap="declared"` for a uniform TF/SF wrapped transverse periodic axis). Unprofiled absorbing axes > 1 % off whole cells stay admitted and emit one `preflight()` `info` row (`absorbing-axis grid rounding`), which `preflight(strict=True)` raises on. | The message names the nearest cell size that fits each wall-to-wall length (WR-90: dx = 1.27 mm fits a = 22.86 mm and b = 10.16 mm). `Simulation(..., snap="declared")` accepts a wall axis with a `wall_axis_off_node` warning; a uniform TF/SF wrapped transverse periodic axis requires a whole-cell length. An automatic `dx` is refined, never coarsened, to a common cell size that fits, down to 0.75 of the automatic size; below that the run is refused with the largest fitting size. | `tests/unit/grid/test_wall_axis_realization.py::test_wr90_strict_refuses_and_names_both_axes`, `::test_simulation_entry_refuses_wr90_before_stepping`, `::test_wall_axis_refused_for_s_measurements`, `tests/contracts/test_domain_length_admission.py::test_solved_period_refused_with_lengths_cells_and_remedy`, `::test_absorber_information_obeys_strict_preflight_contract` |
| A conductor face off the automatic mesh’s uniform x or y lattice | `admission:auto-mesh-xy-lattice` | preflight and realization admission on every lane | The automatic mesh is uniform along x and y. Pass the printed `dx=<value> m` and the profiles from `rfx.mesh_edges.edge_aware_profiles(domain, dx, solids=[<every box whose faces must be nodes>], axes="xyz")`; its `dz_profile` replaces the automatic z mesh. | `tests/contracts/test_auto_z_conductor_planes.py::test_b4_literal_automatic_xy_remedy`, `::test_auto_xy_refusal_before_step` |
| A lumped RLC element whose own E edge is PEC in a declared conductor or PEC domain face | `admission:lumped-rlc-on-pec-edge` | uniform and graded `run()` / `forward()`, including occupancy overrides and `skip_preflight=True`; distributed uniform run; preflight | Cut a gap in the conductor, move the element off it, or move it inside the domain off a PEC wall. Design occupancy keeps its existing edge release; lumped-port releases remain live. | `tests/contracts/test_lumped_rlc_on_pec_edge.py::test_conductor_refusal`, `::test_quiet_edges`, `::test_distributed_v2_uses_element_refusal`, `::test_preflight_reports_assembly_refusal` |
| Two lumped elements that are each solved with their own edge (an inductor, or a series element of two or more parts) on edges that `subpixel_smoothing="full_tensor"` couples: edges of different directions that share a node beside a dielectric face. Under `jax.jit` the coupling is not known, and any two such elements that share a node are refused. | `admission:solved-elements-on-coupled-edges` | uniform and graded `run()` / `forward()` | Put the elements on edges that do not share a node, or use `subpixel_smoothing=True`. | `tests/unit/ports/test_elements_on_full_tensor_edges.py::test_two_solved_elements_on_coupled_edges_are_refused` |
| An f0 surface-impedance sheet whose realized normal plane coincides with a PEC domain face; its loss would be dropped | `admission:f0-sheet-on-pec-face` | uniform and graded `run()` / `forward()`, `compute_waveguide_s_matrix`, `compute_msl_s_matrix`, lumped/wire S-matrix scan, also with `skip_preflight=True`; traced mesh: not reached (no concrete plane) | The refusal names the sheet and face. For loss on that wall use `add_wall_loss(faces=...)` or `add_wall_loss(shape=...)`. A sheet meeting a perpendicular wall only at its rim is unaffected. | `tests/contracts/test_f0_sheet_backed_gap.py::test_s4_pec_domain_face_admission`, `::test_pec_face_loss_refused_for_s_measurements` |
| `add_wall_loss(...)`: Distributed uniform / graded and subgrids | `admission:wall-loss-lane` | `run`, `forward`, slab wrappers | One-device uniform or graded `run()` / `forward()` | `tests/contracts/test_wall_loss_refusals.py::test_wall_loss_refused_by_name`, `::test_wall_loss_solve_refused` |
| `add_wall_loss(...)`: dispersive overlap at a lossy face, Kottke / conformal PEC, traced mesh | `admission:wall-loss-conflicts` | Build / runner admission | Concrete staircase PEC walls with the ordinary E update | `tests/contracts/test_wall_loss_refusals.py::test_wall_loss_refused_by_name`, `::test_runner_admission_site` |
| `add_wall_loss(...)`: Optimization, gradient check, topology, material fit, batched sweep, AD memory estimates | `admission:wall-loss-calculators` | Calculator / diagnostic entry | Uniform or graded `run()` / `forward()` | `tests/contracts/test_wall_loss_refusals.py::test_wall_loss_refused_by_name`, `::test_wall_loss_batched_sweep_refused` |
| `add_wall_loss(...)`: Waveguide including multimode, mixed MSL junction, coax–MSL, the lumped/wire S-matrix scan with `devices=`, current moments | `admission:wall-loss-measurements` | Calculator / monitor entry | Uniform or graded field/probe `run()` / `forward()` | `tests/contracts/test_wall_loss_refusals.py::test_wall_loss_refused_by_name`, `::test_wall_loss_s_measurements_refused` |
| `add_wall_loss(...)`: Design documents, scene artifacts, geometry JSON/SDF, experiment reports and simulation datasets | `admission:wall-loss-export` | Export entry, before writing | These export formats do not carry the wall-loss declaration; keep the Simulation for uniform or graded `run()` / `forward()` | `tests/contracts/test_wall_loss_copies.py::test_export_refuses_wall_loss_by_name` |
| A lossy film, Box or not, that misses its drawn area by more than 1 % in equivalent length; a non-Box lossy film that spans several cell layers or cannot state its area | `admission:film-area` | every mesh | Refine the in-plane mesh or draw a Box, or use `snap="declared"` to accept the declared geometry. | `tests/contracts/test_dc_film_admission.py::test_b4_small_disc_refusal_and_declared_finding`, `tests/contracts/test_film_drawn_size.py::test_t1_box_area_strict_refusal_and_declared_warning`, `::test_film_area_refused_before_step` |
| A lossy film with `eps_r != 1`; on a PMC face; normal to a 2-D model's invariant axis; sharing edges with an f0 sheet; with an edge inside a design box | `admission:film-conflicts` | every path | The message names the film and the conflict. | `tests/contracts/test_film_one_plane.py::test_c4_permittivity`, `::test_c4_geometry_refusals`, `::test_c4_f0_overlap`, `::test_c4_occupancy_design_box_refuses_film`, `::test_distributed_film_permittivity_refused` |
| `precision="float64"` while JAX 64-bit mode is off | `admission:float64-without-x64` | `run()`, `forward()` and gradient entries | Build and run the Simulation inside a scoped `with jax.enable_x64():` block (do not switch it on at module level). | `tests/contracts/test_precision_realized.py::test_off_refuses_before_allocation`, `::test_float64_solve_paths_refused` |
| `precision="float64"` with an oblique TF/SF source using the Bloch method (it would step complex64 fields) | `admission:float64-combinations` | `run()`, `forward()`, before the first step | Declare `precision="float32"`; for float64 use normal incidence. | `tests/contracts/test_float64_refusals.py::test_float64_oblique_plane_wave_refused` |
| A microstrip or coax signal strip drawn behind its line port whose open-stub resonance lies within a factor of 1.5 of the band read | `admission:line-stub` | line ports, also with `skip_preflight=True` | Start the signal strip at the port's grid-node coordinate the message prints, so it covers the port node and nothing behind it. | `tests/contracts/test_line_stub_refusal_1512.py::test_in_band_and_inclusive_near_edges_refuse`, `::test_every_entry_refuses_before_assembly`, `::test_coax_declared_pin_tail_is_guarded` |
| A non-passive coax→microstrip transition matrix (default `strict_passivity=True`) | `admission:transition-passivity` | `compute_coax_msl_transition` — not supported (deprecated); removed after 2.3 | Pass `strict_passivity=False` to get the diagnostic matrix back with a warning. | `tests/unit/sparams/test_coax_msl_transition.py::test_transition_default_raises_on_a_nonpassive_s_and_false_returns_it` |
| An excited drive whose pulse, sampled at the time step, has no value above 10⁻⁶ of its amplitude (a `GaussianPulse` or `ModulatedGaussian` source or port, a coaxial port, a TF/SF source, waveguide or Floquet port); usually `bandwidth` given in Hz instead of as a fraction of `f0` | `admission:undriven-pulse` | `preflight()` (error `undriven_pulse`), `run()`, `forward()`, the S-parameter calculators | Give `bandwidth` as a fraction, e.g. `GaussianPulse(f0=5e9, bandwidth=0.8)`. | `tests/unit/sources/test_source_dc_floor_guards.py::test_undriven_pulse_is_refused_for_every_drive_kind`, `::test_undriven_pulse_is_refused_on_absolute_hz_bandwidth`, `::test_absolute_bandwidth_refused_at_solve` |
| `GaussianPulse(cutoff=...)` below 2.5 | `admission:pulse-cutoff` | `GaussianPulse(...)` | Keep the default `cutoff=3`, or any value from 2.5 up. | `tests/unit/sources/test_source_dc_floor_guards.py::test_gaussian_pulse_refuses_a_cutoff_below_2p5` |
| S-parameters from one record when the record holds two or more drives, or one drive outside the measured port's family, ring-down requests included. Drives are excited lumped and wire ports with an impedance above 0, excited microstrip ports, waveguide and Floquet ports whose amplitude is not a concrete 0.0 (a traced amplitude counts), a TF/SF source and every coaxial port. For a lumped or wire port's S the family is lumped and wire ports; for a waveguide port's S, which every run forms, it is that waveguide port, so a waveguide port beside an excited microstrip port is refused even at amplitude 0.0 | `admission:several-drives-s` | uniform `forward()` on several devices; `forward(ringdown=...)` on both meshes; `forward(port_s11_freqs=...)` when a drive outside the lumped and wire family is present (with two or more lumped and wire ports alone it drives each port in turn, on one device or, on a graded mesh, several); `run()` with no S argument or `compute_s_params=False` on a model with a waveguide port, uniform and graded mesh | Run once per driven port with the others passive (`excite=False`), or use `run(compute_s_params=True)`, which drives one port per run on one or several devices (a passive wire port on a uniform mesh: one device). With a microstrip drive the message also names `compute_mixed_s_matrix()` for lumped/wire + microstrip S, and with a drive outside the family, or from graded `run()`, `run(compute_s_params=False)` for fields. Beside a waveguide port neither applies, because both refuse it: set the microstrip port's `excite=False`. | `tests/contracts/test_lumped_wire_s_isolated_drives.py::test_several_excited_ports_on_several_devices_refused_before_step`, `tests/contracts/test_default_s_admission.py::test_waveguide_microstrip_inventory_only_before_step`, `tests/contracts/test_lumped_wire_s_isolated_drives.py::test_graded_forward_ringdown_without_bins_refused_before_step`, `tests/unit/runners/test_forward_distributed_uniform.py::test_multi_port_forward_requires_one_drive` |
| `ringdown=` with several wire ports, even if only one is driven | `admission:multi-device-ringdown-ports` | Multi-device `forward()` on either mesh and multi-device `run()` on a uniform mesh | Use graded `run()` in one process with one main drive. | `tests/contracts/test_multidevice_ringdown_admission.py::test_same_named_refusal_before_stepping`, `::test_graded_two_wire_run_admitted_forward_still_refused` |
| `run(ringdown=...)` or `forward(ringdown=...)` on a model with a one-cell lumped port (`add_port` without `extent=`); the record-length completion covers wire ports only | No row ID (`NotImplementedError`) | `run()`, `forward()` | Use a wire port, `add_port(..., extent=...)` with `impedance > 0`; a one-cell wire port (`extent=` one cell) is admitted. | `tests/unit/sparams/test_ringdown_run.py::test_what_the_completion_does_not_cover_is_refused`, `::test_graded_lumped_ringdown_refused`, `tests/unit/sparams/test_ringdown_forward.py::test_what_the_completion_does_not_cover_is_refused` |
| `compute_rcs` on a non-uniform (graded) grid, at normal or oblique incidence; it steps the uniform Yee loop, and on a z-graded grid with a conductor that run diverged | `admission:rcs-graded-grid` | `compute_rcs` | Use a uniform `Grid`. | `tests/unit/farfield/test_oblique_rcs_absolute_sigma.py::test_a_graded_grid_is_refused_at_every_incidence` |
| A far-field box (`add_ntff_box`) in a model with a PEC, PMC or zero-depth absorbing face (a symmetry plane, an infinite ground plane, a waveguide port's guide walls); `compute_rcs(boundary="periodic")` at normal incidence | `admission:ntff-mirror-face` | `run()`, `forward()`, `compute_rcs` | Draw a finite ground plane as geometry and keep every face absorbing. Periodic faces are not refused: the model is one cell of an infinite array, and gain and efficiency are those of a cell inside it. | `tests/contracts/test_ntff_boundary_admission.py::test_ntff_boundary_table`, `::test_rcs_boundary_table` |
| Traced geometry of a Box or a magnetic body, or traced mesh widths along an axis that some magnetic Box does not span, with smoothing and a magnetic or traced permeability, or a magnetic cut with any non-Box medium, a traced `mu_r` or `mu_r < 1` in it or beside it, `"kottke_pec"` or conformal PEC. | `admission:magnetic-smoothing` | `run()` and `forward()` | Align magnetic interfaces with grid faces or use `subpixel_smoothing=False`. To average a cut, use `subpixel_smoothing=True` without conformal PEC and declare `mu_r ≥ 1` on Box media. Keep all geometry and mesh widths concrete when tracing `mu_r` away from the cut, or turn smoothing off. A `mu_r_override` on one device sets every cell, and nothing is averaged. | `tests/contracts/test_magnetic_smoothing.py::test_remaining_refusals`, `::test_a_traced_permeability_at_a_cut_is_refused_by_name`, `::test_magnetic_geometry_refused_at_entry` |
| A gradient with respect to a declared shape's size or position (a sphere radius, a box corner) | `admission:shape-gradient` | `run()`, `forward()` under `jax.grad` or `jax.jacfwd` | Differentiate through material overrides or a design region. `jit` and `vmap` over a dielectric `Sphere` or `Cylinder` dimension still run subject to the magnetic smoothing restrictions above. A PEC `Sphere` radius traced by `jit` or `vmap` is refused by name (`TracedShapeDimensionError`), and so are a PEC `Cylinder` radius, height or centre and a PEC `Sphere` centre on a concrete mesh; under `jit` on a traced mesh profile the PEC `Cylinder` cases and the PEC `Sphere` centre run (`tests/contracts/test_traced_pec_dimension.py`). | `tests/unit/runners/test_shape_gradient_refusal.py::test_a_declared_dimension_gradient_refuses`, `::test_a_graded_shape_gradient_refuses`, `::test_b_jacfwd_shape_refuses` |
| `precision="float64"`, or `float32` under JAX 64-bit mode, on the Apple-silicon `mps` JAX backend | `admission:mps-float64` | every run, forward, sweep and S-parameter entry | Run `float32` with JAX 64-bit mode off there, or run `float64` on CPU or CUDA. | `tests/contracts/test_precision_realized.py::test_mps_backend_refuses_float64_before_allocation`, `::test_mps_backend_refuses_float32_under_x64`, `::test_float64_solve_paths_refused` |
| A continuous drive followed by a nonfinite point-source sample table or a driven waveguide port without its incident table | `admission:decay-drive-end` | `run_until_decay` with a positive threshold and automatic drive end, for both energy and radiated flux | Supply finite samples and initialize driven waveguide ports with `dt` and `dft_total_steps`. | `tests/unit/measurement/test_decay_rule.py::test_continuous_drive_does_not_hide_a_nonfinite_source`, `::test_waveguide_port_without_its_applied_table_is_refused` |
| A flux monitor with `dft_window="hann"` or `"tukey"` in a run stopped by `until_decay`; `decay_energy_consecutive` below 2 | `admission:decay-stop-inputs` | `run(until_decay=...)`, uniform and graded mesh | Keep the default `dft_window="rect"` or run a fixed `n_steps`; pass `decay_energy_consecutive` of 2 or more. | `tests/contracts/test_decay_stop_one_rule.py::test_windowed_flux_monitor_is_refused_with_until_decay`, `::test_energy_criterion_refuses_fewer_than_two` |
| A probe, point source, lumped port or wire port inside the CPML pad | `admission:absorber-point` | every run, forward, sweep and material-fit path, and preflight | Move it to the interior, or pass `allow_in_absorber=True` on that `add_*` call to keep the pad position (its fields are absorber-attenuated). A position beyond the grid is always refused. | `tests/contracts/test_absorber_placement_one_rule.py::test_every_solve_lane_refuses_before_stepping`, `::test_material_paths_apply_pad_probe_rule`, `::test_point_placement`, `::test_located_pad_refusal` |
| A PEC `Box` or `Sphere`, sheet, film, wire or wall axis whose solved extent misses its drawing by more than 1 % on an interior axis, under strict snap | `admission:realization-miss` | every run and forward path; on a traced mesh or shape it is judged on `nominal_profiles` | Move the edge to a node, refine, or place nodes on the drawn edges with `rfx.mesh_edges.edge_aware_profiles`. Under declared snap it warns; dielectric and other material volumes only warn. | `tests/contracts/test_realization_one_rule.py::test_verdict_boundary` |
| A microstrip port declared `mode="uniform"` or `mode="eigenmode"` in a coax-to-microstrip transition | `admission:coax-msl-port-mode` | `compute_coax_msl_transition(...)` — not supported (deprecated); removed after 2.3 | Declare the microstrip port with `mode="laplace"`, the default. | `tests/contracts/test_coax_msl_mode_refusal.py::test_coax_msl_mode_contract` |
| `subpixel_smoothing` on traced cell widths without `nominal_profiles`, when a later shape repeats an earlier permittivity and joining them depends on their distance | `admission:smoothing-traced-join` | `forward()` with a traced mesh profile | Declare `nominal_profiles` for every traced mesh axis. | `tests/contracts/test_declared_order_smoothing.py::test_traced_mesh_without_nominal_names_entries` |
| `subpixel_smoothing` on traced cell widths with a dielectric body that has a surface where the mesh can move, a body that ends at a metal or magnetic wall at the end of the axis included: smoothing keeps the drawn coordinate, so the derivative would not be that of the changed body | `admission:smoothing-traced-surface` | `run()` and `forward()` with a traced mesh profile | `subpixel_smoothing=False`, where a body follows its cells; or declare with `NominalProfile(cells, traced_cells=(first, last))` that the cells up to the body's end stay fixed. A Box or a Cylinder along the axis keeps its smoothing if it starts on fixed cells or at the low end of the axis and is drawn to the declared length at an absorber, or past a metal or magnetic wall (at a magnetic wall only with `mu_r` 1); the run is refused if its cells end more than one cell past that length, or past the end of the body at such a wall. | `tests/contracts/test_smoothed_face_on_traced_mesh.py::test_a_body_that_can_move_is_refused_in_every_calling_mode` |
| Traced cell widths that put a body on other cells than `nominal_profiles` does: a face of a dielectric or metal body on another node, a round body or a resistive film with another cell, a sheet with a surface impedance on another mesh edge. A thin metal sheet stays on its nodes and is not refused. Without `nominal_profiles` a move is not judged; metal thinner than one of the traced cells it lies in is refused | `admission:traced-mesh-moved-body` | `run()` and `forward()` with a traced mesh profile, also with `skip_preflight=True` and on several devices | Set `nominal_profiles` to the cell widths of the run and draw the body at its current place. | `tests/contracts/test_moved_bodies_on_traced_mesh.py::test_a_face_on_another_node_stops_the_run_in_every_calling_mode`, `::test_a_body_that_changes_its_cells_is_refused` |
| `subpixel_smoothing=True`, `"kottke_pec"` or `"full_tensor"` with a dielectric shape that has no signed distance function: `MeshShape`, `Via`, `PolylineWire`, `CurvedPatch` or a custom shape that gives only a mask (#3633). Smoothing has no surface for such a body. | `admission:smoothing-no-signed-distance` | `run()` and `forward()`, uniform and graded. Not refused: `compute_smoothed_eps` and its graded and inverse forms called with bare pairs, which paint the body as its cell-centre mask | Use `subpixel_smoothing=False` for the scene, or declare the body as a `Box`, `Sphere` or `Cylinder`. | `tests/contracts/test_smoothing_refuses_no_sdf_dielectric.py::test_smoothing_refuses_dielectric_without_sdf` |
| A traced probe, port, DFT plane, flux monitor, far-field box or current-moment position, or traced PEC geometry that sets a wire port's live cells | `admission:traced-measurement-position` | every run and forward path | Declare these positions outside the traced function; differentiate material or source parameters instead. `optimize(jit=True)` falls back to its eager route. | `tests/contracts/test_measurement_plan_seam.py::test_b5_refuses_nodes` |
| `add_port(...)` or `add_msl_port(...)` with an impedance that is NaN or infinite | `admission:port-impedance` | `Simulation.add_port`, `Simulation.add_msl_port` | Give a positive, finite impedance. | `tests/contracts/test_soft_source_not_port.py::test_port_constructors_refuse_nonfinite_impedance` |
| A `Sphere`, or a `Cylinder` crossed through its radius, that is not PEC and whose radius is below half the diagonal of the cell containing its centre (0.866 of the cell on a uniform mesh; 0.707 for a `Cylinder`'s cross-section), also as a CSG leaf or in a refinement region | `admission:small-curved-body` | every run and forward path; a 2D grid, a centre outside the grid, and a traced centre or mesh keep the empty-cell refusal, and a traced radius is checked in compiled code | Give the body more cells: refine the mesh or enlarge the body. `preflight()` warns for an admitted dielectric body under three cells across. | `tests/contracts/test_curved_body_size_refusal.py::test_sphere_on_a_node_is_judged_against_the_band_above_the_half_diagonal`, `::test_traced_radius_below_the_cell_is_refused`, `::test_material_sweep_applies_the_size_rule_to_a_non_pec_body_only`, `::test_small_dielectric_body_warning`, `::test_small_dielectric_sphere_refused_before_step` |
| A low-level waveguide port (`init_waveguide_port`, `init_multimode_waveguide_port`) whose aperture includes the node row beyond a high electric wall, built against a uniform `Grid` | `admission:waveguide-whole-plane` | the low-level waveguide-port builders, and a run or extraction given such a port | Use the cell span `(0, n - 1)`, as `Simulation` builds it. Built from a scalar `dx` or a graded grid the builders warn instead; see known limitations. | `tests/unit/ports/test_waveguide_whole_plane_aperture.py::test_initializers_refuse_uniform_node_plane`, `::test_loops_refuse_prebuilt_node_plane`, `::test_extractors_refuse_before_stepping`, `tests/unit/geometry/test_subpixel_pec.py::test_waveguide_port_refuses_node_plane_with_or_without_conformal_faces` |
| An oblique Bloch plane wave (`angle_deg` beyond ±0.01°, `method='bloch'`) with off-diagonal node coupling (`subpixel_smoothing='full_tensor'`, or a node tensor given to the low-level `run`), `'kottke_pec'` smoothing with a PEC shape, conformal PEC, a PEC occupancy override with `pec_occupancy_model='kottke'`, or an inverse permittivity tensor with a PEC mask or occupancy given to the low-level `run` | `admission:oblique-bloch-material` | `run()`, `forward()`, also with `skip_preflight=True` or `tfsf_angle_override`, on the uniform mesh; the low-level `run` | Use normal incidence, or turn that input off: `subpixel_smoothing=True` instead of `'full_tensor'`, no PEC shape with `'kottke_pec'`, conformal PEC off, or no `pec_occupancy_override`. These updates do not apply the Bloch phase. Diagonal smoothing, `'kottke_pec'` on a dielectric, and Debye, Lorentz, Drude and mixed pole materials run. | `tests/contracts/test_oblique_bloch_material_admission.py::test_oblique_material_admission_before_scan`, `::test_forward_angle_override_material_admission`, `::test_low_level_node_tensor_refused`, `::test_low_level_kottke_with_pec_refused` |
| An oblique Bloch plane wave with a Kerr (χ³) material, `chi3 != 0` | `admission:oblique-bloch-kerr` | `run()`, `forward()`, uniform mesh | Use normal incidence, or `chi3=0`. | `tests/unit/materials/test_kerr_sources_and_absorber.py::test_a_kerr_material_under_an_oblique_bloch_wave_is_refused` |
| `subpixel_smoothing` beside a magnetic wall (`"pmc"`) with a conductor whose surface lies within half a cell of the wall, or with a dielectric `Sphere`, or a `Cylinder` that is round across the wall, whose centre lies behind the wall while the body reaches inside. The wall shows a mirror image that no smoother reads. | `admission:smoothing-magnetic-wall` | `run()` and `forward()`, uniform and graded | Extend the conductor at least one cell beyond the wall. Put the centre of the curved body on the wall or inside the domain. Or use `subpixel_smoothing=False`. | `tests/unit/boundaries/test_pmc_declared_face.py::test_smoothing_refuses_conductor_surface_near_face`, `tests/unit/boundaries/test_smoothing_magnetic_wall.py::test_conductor_on_the_wall_is_refused_a_period_away`, `::test_conductor_between_the_nodes_is_refused`, `::test_curved_body_centred_behind_the_wall_is_refused` |
| `subpixel_smoothing="full_tensor"` on several devices or with `forward(distributed=True)`, with a refinement region, or given to `compute_waveguide_s_matrix` | `admission:full-tensor-paths` | `run()`, `forward()`, `compute_waveguide_s_matrix(...)`, and the lumped/wire S-matrix scan and `rfx.runners.run_uniform` called directly | Several devices or a refinement region: drop the smoothing (these paths refuse `True` too), or run on one device without refinement. `compute_waveguide_s_matrix`: `subpixel_smoothing=True` on a uniform mesh; on a graded mesh the calculator takes no smoothing. | `tests/unit/runners/test_full_tensor_smoothing.py::test_full_tensor_refused`, `::test_waveguide_s_driver_refuses_full_tensor` |
| `run(ringdown=...)`, `forward(ringdown=...)` or `until_identified=True` with a drive whose waveform samples or time step are traced (a traced waveform parameter, or a traced graded mesh without `dt=`, under `jax.grad`, `jax.jvp`, `jax.vmap` or `jax.jit`): its off time inside the identification window cannot be judged | `admission:ringdown-traced-drive` | `run()`, `forward()` | Declare that waveform with concrete values (S does not depend on the drive's amplitude), or pin `dt=`. | `tests/unit/sparams/test_ringdown_traced_drive.py::test_traced_drive_refuses` |
| A traced `normal_axis`, `plane_index`, `i_range` or `j_range` in `add_pinned_sheet` (under `jax.grad`, `jax.jvp`, `jax.vmap` or `jax.jit`) | `admission:pinned-sheet-traced-index` | `Simulation.add_pinned_sheet` | Pass Python ints: the sheet moves by whole nodes, so a node index has no derivative. To move the sheet continuously, keep its index fixed and trace the cell widths around it (a graded mesh with `nominal_profiles=`). | `tests/unit/materials/test_pinned_sheet_traced_index.py::test_traced_node_indices_refuse` |

## S-parameters

`run()` computes the port S-matrix by default where its path supports it (pass `compute_s_params=False` to skip it; lumped ports give the full matrix by default on uniform and graded meshes, whatever number of them is driven); `forward()` computes it only when `port_s11_freqs` is given.

This part answers three questions for each public primitive: does it define a
port impedance and a reference plane, which calculator computes its
S-parameters, and what evidence and restrictions apply to that calculation now.
It replaces the former `sparameter_support_matrix.md`. The machine-readable
companion is [`sparameter_support_matrix.json`](sparameter_support_matrix.json),
published as `/rfx/api/support/sparameter_support_matrix.json`; it still
carries each family's evidence record in full. Raw voltage/current replay is
described in [`sparameter_dump_replay.md`](sparameter_dump_replay.md).

### Which calculator

If you are not sure which calculator your model needs, ask the simulation
instead of guessing from the table:

```python
sim.s_matrix_lane()          # -> 'compute_waveguide_s_matrix'
res = sim.compute_s_matrix() # calls that calculator with your keyword arguments
```

`Simulation.compute_s_matrix(**kwargs)` reads the registered ports, picks one
calculator and forwards every keyword argument to it unchanged: you get that
calculator's defaults, checks, warnings and result type, exactly as if you had
called it directly. `Simulation.s_matrix_lane()` returns the same choice as a
string and runs no simulation, so you can check it on a half-built model.

| Registered ports | Calculator |
|---|---|
| waveguide ports only | `compute_waveguide_s_matrix(...)` |
| microstrip ports only | `compute_msl_s_matrix(...)` |
| one coaxial port only | **ambiguous**: pass `method="compute_coaxial_line_reflection"` or `method="compute_coaxial_two_port"` |
| one coaxial + one microstrip port | `compute_coax_msl_transition(...)` — not supported (deprecated); removed after 2.3 |
| lumped/wire `add_port(...)` + microstrip | `compute_mixed_s_matrix(...)` |
| lumped/wire only | `s_matrix_lane()` returns `"run(compute_s_params=True)"`; `compute_s_matrix()` raises and names it, because `run()` returns a `Result`, not an S-matrix result |
| anything else | raises, naming the registered families and the calculator each one has |

`compute_s_matrix` never chooses between the two coaxial calculators (their
registrations are identical; only you know which measurement you meant), and it
never calls `run()` for you, because `run()` has no default simulation time to
supply. `method=` replaced `lane=` in 2.0; `lane=` still works through 2.x with
a `DeprecationWarning`.

### Result convention

Full matrices are indexed `S[receiver_port, driven_port, frequency_index]` with
shape `(n_ports, n_ports, n_freqs)`; frequencies are in Hz with shape
`(n_freqs,)`. A `*_mag_abs_diff` metric is an absolute difference in linear
magnitude unless it says dB.

Passivity, reciprocity, replay and warning checks are necessary, but none of
them alone shows that a result is accurate. The automatic checks also differ by
calculator: the microstrip and waveguide calculators check the power in every
driven column; lumped and wire results are checked for non-finite values, a single
`|S|` above 1.1 and a largest singular value above 1.01; `compute_coaxial_line_reflection(...)` warns when
|S11| is above 1.01, and `compute_coaxial_two_port(...)` has the shared passivity check. An absent warning
therefore means different things for different port families.

### API summary

| Primitive | Calculation API | Result | Current status |
|---|---|---|---|
| Lumped `add_port(..., extent=None)` | `run(compute_s_params=True, s_param_freqs=...)` | `Result.s_params`, `Result.freqs` | **limited**: a one-cell feed with a scalar reference impedance, not a transmission-line mode; uniform or graded mesh |
| Lumped `add_port(..., extent=None)` | `forward(port_s11_freqs=...)` | `ForwardResult.s_params`, `.freqs` (shape (ports, ports, frequencies): every column; with `distributed=True` on a uniform mesh the driven port's column, the others NaN) | **limited**: uniform or graded mesh, one device or several |
| Wire `add_port(..., extent=...)` | `run(compute_s_params=True, s_param_freqs=...)` | `Result.s_params`, `Result.freqs` | **limited**: a feed spread over `extent`; on a graded mesh experimental |
| Wire `add_port(..., extent=...)` | `forward(port_s11_freqs=...)` | `ForwardResult.s_params`, `.freqs` (shape (ports, ports, frequencies): every column; with `distributed=True` on a uniform mesh, or with `ringdown=`, the driven port's column, the others NaN) | **limited**: uniform or graded mesh, one device or several |
| `add_msl_port(...)` | `compute_msl_s_matrix(...)` | `MSLSMatrixResult.S`, `.freqs`, `.Z0`, `.beta`, `.port_names`, `.reliable`, `.probe_clearance`, `.beta_railed`, `.reference_impedances` | **limited**: quasi-TEM (`mode="laplace"`) on a uniform mesh; on a graded mesh experimental; experimental `mode="eigenmode"` on one device |
| `add_waveguide_port(...)` | `compute_waveguide_s_matrix(...)` | `WaveguideSMatrixResult.s_params`, `.freqs`, `.port_names`, `.port_directions`, `.reference_planes` | **limited** to the documented single-mode checks below. Graded meshes remain experimental outside the stated cases. |
| `add_waveguide_port(...)` | `run(...)` | `Result.waveguide_sparams[name]` | **limited** to per-port output. With one driven port, `s_driven` gives its column in both `run()` and `forward()`. |
| `add_coaxial_port(...)` | `run(...)` / `forward(...)` | `Result` / `ForwardResult` | **experimental**: one device, uniform cells throughout the feed; reference-plane S11 and occupancy gradients; antenna-level independent-solver result not yet shown |
| `add_coaxial_port(...)` | `compute_coaxial_line_reflection(...)` | `CoaxialLineReflectionResult` | **limited**: one `face="top"` port on a line the calculator builds itself |
| `add_coaxial_port(...)` | `compute_coaxial_two_port(...)` | `CoaxialTwoPortResult` | **limited**, validated with scope: one through-line family, symmetric (TM0n) discontinuities only |
| `add_coaxial_port(...)` + `add_msl_port(...)` | `compute_coax_msl_transition(...)` | `CoaxMSLTransitionResult` | **not supported (deprecated); removed after 2.3**; result remains **experimental**, diagnostic only: the matrix is not passive (mechanism unresolved) and is refused by default |
| `add_port(...)` + `add_msl_port(...)` | `compute_mixed_s_matrix(...)` | `MixedSMatrixResult` | **experimental**, diagnostic: magnitudes not checked against another solver; the default passivity projection changes the diagonal |
| `add_floquet_port(...)` | no documented high-level S-parameter API | none | **experimental**: diagnostic helpers at normal incidence only |
| Sources, plane wave, probes, DFT planes, flux monitors | none | field, resonance or flux results | **not a port**: no impedance and no reference plane |

### Lumped port

A one-cell feed or load with a positive scalar reference impedance. It is not a
transmission-line mode. Circuit elements use `add_lumped_rlc(...)` and do not
define an S-parameter port.

- Checked against a closed form: a lumped port or one-cell wire port and a
  resistive shunt on an internal TEM through-line, with a PEC filament inside a
  rectangular PEC outer conductor and the line continuing through both
  absorbers (`tests/unit/ports/test_lumped_port_known_load_line.py`,
  `tests/_interior_tem_line.py`). At loads `R/Zc = 0.5, 1, 2`, the slow
  `test_internal_coax_three_mesh_trend` checks 250, 125 and 62.5 µm cells with
  a fixed 1.25 mm port-to-load separation, at 1, 2.5, 5, 7.5 and 10 GHz.
  It asserts first-order decay of complex S11 error and phase error relative
  to the pure-resistance answer, on both adjacent mesh pairs at every bin.
  A finite-cell series-inductance residual remains at the source and load;
  each complex and phase residual must agree with that prediction within 10%.
  The last recorded run of that test gave fitted orders of 0.9903–0.9994;
  its finest mesh still has a maximum complex S11 error of 0.01514 and a phase
  error of 1.54° across both port types, all three loads and all five bins.
- A two-port line with a shunt port at each end is checked against its
  closed form (`|S11|` within 0.05, `|S21|` within 0.01), and the lumped and
  wire calculators give the same complex matrix on the same cells (to 1e-6) (`tests/unit/ports/test_lumped_two_port_matched_line.py`).
  For both port types at 0.5 mm separation, the largest absolute magnitude
  errors against the pure network on 0.1, 0.05 and 0.025 mm meshes were
  0.00817, 0.00325 and 0.00144 dB for S11 and 0.00822, 0.00366 and
  0.00174 dB for S21. The error in each of the four entries fell at
  2.5, 5, 7.5 and 10 GHz. At 1 GHz it fell and then rose slightly,
  staying below 0.00011 dB. These are diagnostic results from the
  regression fixture, which skips preflight and has no per-bin tail check.
- The extractor's algebra and its replay from stored voltages and currents are
  checked (`tests/unit/sparams/test_sparam.py`,
  `tests/unit/sparams/test_port_dump_replay.py`). Algebra and replay checks do
  not show that the port is calibrated.
- **Gradient with a longer record.** On one device and a uniform mesh,
  `forward(port_s11_freqs=...)` gives complex S11 at the feed. The shunt-line
  test varies the load resistance at fixed port impedance. It compares
  dS11/dR at 8400 steps with 12600 and 16800 steps at 1, 2.5, 5, 7.5 and
  10 GHz. Both changes must stay within 1% of the shorter derivative's
  magnitude at each frequency
  (`tests/unit/autodiff/test_uniform_s_record_length.py`).

Analytic extractor and V/I replay checks validate the extraction algebra and its
reproducibility; they do not establish a generally calibrated lumped-port
result. `run(compute_s_params=True)` returns lumped-port S on uniform and graded
meshes; on a graded mesh `run()` drives each port in turn, one column per run.
`forward(port_s11_freqs=...)` runs on uniform and graded meshes, on one device or with `distributed=True`. A plane wave, waveguide ports or another port family cannot share this
calculation.

### Wire port

A feed spread along `extent`. Use `add_msl_port(...)` when the model is a
distributed microstrip line.

- The same shunt-port line closed form as the lumped port, the same matrix as
  the lumped port on one cell (to 1e-6), and the same replay checks (`tests/unit/sparams/test_twoport_wire_port.py`,
  `tests/unit/sparams/test_wire_port_sparams_forward.py`).
- **Wire reference planes.** With `reference_plane_cells=10`,
  `tests/locks/test_refplane_port_waves.py` compares `|S21|` on one 16 mm
  thru at 0.5 mm pitch with the square root of absorbed over launched power
  from rfx's own closed-box flux measurements. This checks internal consistency.
  `tests/contracts/test_wire_line_mode.py` compares the phase of S11 of a shorted air line in a metal box with the
  closed form on 1 mm cells, within 1 degree also where the middle of the planes is a quarter wavelength from the short.
  Accuracy against an independent transmission curve remains unknown.
- Absolute calibration is limited by the feed model; a replay check is not a
  modal-port calibration.

The nonuniform wire calculation is experimental: regression and gradient
coverage on a graded mesh are not RF validation.

### Microstrip-line port

`compute_msl_s_matrix(...)` with the quasi-TEM (`mode="laplace"`) model. It
runs one simulation per driven port and extracts S from voltage and current
probes downstream of each feed.

- **What `S` is.** S is the raw extracted power-wave matrix, referenced to each
  port's declared `impedance=` (default 50 Ω) in `result.reference_impedances`; the waves are formed at the analytic
  (Hammerstad–Jensen) line impedance, reported in `result.line_impedances`. The
  same S is returned on every channel, including under `jax.grad`. A raw S may
  exceed `‖S‖₂ ≤ 1`: `sigma_max_excess` records the excess per frequency point
  and a warning names the worst one. A passive structure cannot scatter more
  power than it receives, so such points are a measurement artifact; read
  `settling_db` and `reliable` to see which. `enforce_passivity=True` returns
  the projected matrix and keeps the measured one in `S_raw`; it is not
  applied under `jax.grad` or on the `eps_override` channel, where S stays raw.
- **Gradient with a longer record.** On one device and a uniform mesh,
  the through-line test varies relative permittivity under the middle of
  the strip with `eps_override`. It compares the complex derivative of raw
  S21 at the 50 Ω feed references at 2100 steps with 3150 and 4200 steps
  at 6, 8, 10, 12 and 14 GHz. Both changes must stay within 1% of the shorter
  derivative's magnitude at each frequency
  (`tests/unit/autodiff/test_uniform_s_record_length.py`). This checks record
  length only. The finite-difference comparison uses band-mean squared
  transmission magnitude (`tests/unit/autodiff/test_msl_ad_fd_converged.py`).
- **The fitted `Z0` and `beta` are diagnostics and do not enter S**
  (`tests/unit/sparams/test_msl_fitted_beta_does_not_enter_s.py`).
  If both assignments of the wave directions fit the probe voltages to within
  1 % in relative L2 norm over the ±35 % search, the fit returns NaN for
  `Z0` and sets `beta_railed`. Discard the fitted `beta` too. This can happen
  even on slightly uneven probes near a half wavelength apart. Change the
  spacing to move away from that ambiguity.
- **`reliable`** flags weak signals per port and frequency. It can be
  `None` when JAX tracing prevents access to concrete voltage and current samples.
  Because S is solved jointly over the drives, a `False` entry at any port
  spoils the whole slice `S[:, :, k]`: filter with `np.all(reliable, axis=0)`.
  A `True` entry is not an accuracy guarantee.
- **Probes near a reflector.** `probe_clearance` reports whether the probes are
  clear of the next discontinuity. When it reports `insufficient`, the fitted
  `Z0` and `beta` cannot be read (`beta_railed` flags the symptom; `reliable`
  does not), and nothing bounds the error of S. Lengthen the uniform feed or
  move the reference plane; raising `n_probe_offset` alone moves the probes
  toward the reflector. `preflight()` and
  `preflight_sparameters(calculator="msl")` report the condition before a run.
- **Thru line.** On one uniform mesh, `tests/unit/sparams/test_msl_port_integration.py`
  checks band means over 3.0–4.5 GHz. It requires mean `|S21|` in (0.90, 1.05)
  and mean fitted `Re(Z0)` at the driven port in (40, 65) Ω. The test gives
  no per-frequency error bound for transmission or impedance.
- **Chain battery.** The 300 µm substrate ladder compares with its own finest
  mesh. The following openEMS comparison applies only to the 254 µm board.
- **Open-stub notch filter: the mesh ladder** (`tests/crossval/msl_notch_filter/`,
  a mesh-ladder case run monthly on a GPU and required before a release). One
  600 µm line with one 12 mm open stub, on εr 3.66, h 254 µm. The cells are
  h/2, h/4 and h/6 in z. In the plane of the metal the mesh is graded by
  `edge_aware_profiles`, so the last nodes of the trace, the stub width and the
  12 mm stub lie 0.35 cell inside their drawn edges on every rung. The notch reads 3.6680,
  3.6705 and 3.6722 GHz, steps +0.068 % and +0.047 %. Both steps are smaller than
  the notch estimator's own offset, which moves by about 0.1 % over the ladder with
  where the notch falls between frequency bins, so no order of convergence is
  established. On a uniform mesh the same board
  solves the trace 470, 552 and 580 µm wide, and the notch does not converge
  (steps +0.002 % and −0.380 %). Grade such a board with
  `edge_aware_profiles`, which places the last node of each conductor edge
  0.35 of a cell inside the drawn edge, the offset of square cells. The raw S exceeds unit
  column power by up to 0.22 % here; see the known limitation on a close, thin absorber above the line.
- **Open-stub zero at a T junction** (by-hand comparison with openEMS,
  2026-10; not a CI test). One feed line (2.38 mm) meeting a wider line
  (2.58 mm) as the stem of a T, with one 5.56 mm open stub, on εr 2.2,
  h 0.794 mm: the transmission zero converges with the mesh (7.598, 7.646,
  7.663 GHz at cells h/4, h/8, h/12; steps 0.64 % and 0.22 %) and lies 0.35 %
  below openEMS (7.690 GHz with its absorbing walls 35 h and 12 h from the
  strip; its last refinement step 0.09 %). The depth of a deep null is not judged.
  Along the line at 7.0 GHz, the line-voltage phase of rfx and openEMS differs
  by up to 3.04° at the far end of the line, outside a 2° bar; at the zero, the
  −3 dB corner (+0.90 %) and seven other frequencies (at most 1.40°) they
  agree. No third solver ran this structure, so which solver departs is not
  known. This compares a field along the line, not a number S reports.
- **Two open stubs through two such junctions** (a two-stub stopband filter
  with two transmission zeros, the Sheen low-pass layout; by-hand comparison
  with HFSS, 2026-10; not a CI test). HFSS ran three tetrahedral meshes
  (142 000 to 628 000 tetrahedra, converging) with wave ports five strip widths
  wide; rfx ran cells h/4, h/8 and h/12 of the 0.794 mm substrate, converging
  (each zero's step shrinks by 0.28 to 0.35 per refinement). Against the
  finest HFSS mesh, rfx's |S21| is within 0.68 dB wherever both are above
  −20 dB, both zeros are within 0.53 % (−0.46 % and +0.53 %) and the −3 dB
  stopband edges within 0.31 %. Against openEMS the lower zero differs by
  1.33 %; HFSS places it between the two FDTD solvers (rfx −0.46 %, openEMS
  +0.86 %). The group delay is 0.7 to 1.0 % above HFSS at h/12,
  at the 1 % bar; see the known limitations.

Nonuniform `mode="laplace"` and `mode="uniform"` have internal regression
coverage. The specific notch cases above do not establish general accuracy
on graded meshes. Treat other configurations as experimental. Experimental `mode="eigenmode"`
drives the outgoing voltage on both sides of the feed. It adds no load.
On one device, `run()`, `forward()` and `compute_msl_s_matrix()` use the
same discrete section on either mesh. The strip and substrate must continue
unchanged through the rear absorber. Use at least 16 cells there and omit
`terminates`. The mode requires a supported section and excludes mixed
ports, the current-moment monitor and export to other solvers. Subgridding, a plane
wave and other port families are refused for this calculation. The trace must
be hard PEC (a `Box`, a zero-thickness `Box` or a PEC `add_thin_conductor`
sheet); a lossy (`surface_impedance_f0=`) sheet may be used for other metal on
the board. Draw the trace at the width it is solved at: preflight refuses a
mismatch, and a trace end fed by a port is solved where it is drawn.

### Rectangular-waveguide port

Use `compute_waveguide_s_matrix(...)` for a full matrix of at least two ports.
With `normalize="flux"`, each driven mode has a matched reference run.
The settling check includes all the modes of its physical port used in the reference subtraction.

- **Propagation band.** The stepped frequency sin(π f dt)/(π dt) must exceed the mode cutoff
  by more than eight machine epsilons of the read precision relative to that cutoff.
  The frequency must also be below Nyquist and travel on the longest cell crossed.
  An S entry is NaN if either mode cannot travel. Withheld bins do not spoil derivatives of valid entries.
  Each mode contributes only its travelling frequencies to the echo window.
  A snapshot checks both cells beside the requested plane. Outside their common band it raises
  `ValueError` for a concrete frequency and returns NaN for a traced frequency.
- **Phase residual.** The comparison with −βL assumes constant axial pitch.
  With axial grading the result carries `None` and a reason in `s21_phase_residual_meta`.
  Local reference shifts on constant-pitch sections remain available.

- **One driven column.** Set every other amplitude to a concrete
  zero to read
  `waveguide_sparams[name].s_driven` from `run()` or `forward()`. The recorded
  dielectric-step comparison of `|S11|` and `|S21|` with the closed form over
  7.0–7.9 GHz used three uniform and three graded meshes for `run()` only.
  `tests/oracle/test_waveguide_one_driven_column.py` checks both calls on
  one mesh of each kind. On those meshes it also compares the `forward()`
  slab derivative d|S21|/dεr with a finite difference of the closed form.
  The uniform phase check compares with the unnormalized matrix column
  (`tests/unit/ports/test_waveguide_one_driven.py`). These tests give no
  three-mesh accuracy bound for `forward()`, its derivative or graded phase.
- **Uniform single-mode magnitude.** The port battery requires column power
  below 1.02 with a reflecting obstacle and a PEC short's `|S11|` at least
  0.99 (`tests/oracle/test_waveguide_port_validation_battery.py`). The
  two-port contract checks the effect of moving the reference planes
  (`tests/unit/sparams/test_waveguide_twoport_contract_v1.py`).
- **Historical comparisons.** The slab fixtures for WR-340, WR-62, WR-28,
  WR-15 and WR-10 cover two pitches per band against the closed form.
  The WR-90 comparison with Palace covers magnitude on one mesh for an
  empty guide, a PEC short and a slab (`tests/fixtures/waveguide_broad_e5/`).
  These files provide no current three-mesh magnitude or phase verdict.
- **Group delay near cutoff.** The empty WR-340 record
  (`tests/fixtures/waveguide_group_delay/wr340_near_cutoff_group_delay_envelope.json`)
  uses a finite difference of phase on one mesh. Its replay test was removed.
  Accuracy of the fitted phase slope near cutoff remains unverified.
- **The WR-90 chain**: single-mode S on a uniform mesh on the `normalize=False`
  and `normalize="flux"` paths, three meshes, thru / PEC short / slab, with
  gradients (`tests/oracle/test_waveguide_chain_battery_v18_close.py`). On an
  empty guide the `normalize=False` path keeps the column power within 2.5e-5 of 1
  over 8.2–12.4 GHz with 18 or more cells across the broad wall.
- **Gradient accuracy on a uniform mesh** (`normalize="flux"`, forward-mode
  d|S21|/dεr of a dielectric insert, against a closed form): the gradient's
  discretization error converges at the same order as |S21|'s, but is about
  6 times the |S21| error on a full-cross-section slab and 1.6 to 3.4 times on
  an iris-coupled cavity with Q about 100. Both are dominated by the shift of
  the resonance on the mesh. On the cavity the gradient needs about twice the
  record |S21| needs (measured; record kept with the project).
- **Near cutoff, empty WR-90, `normalize=False`**: |S11|²+|S21|² is 0.006–0.07 %
  below 1 at f/fc 1.07–1.2. The largest part lies next to cutoff and falls slowly
  with the mesh: 0.070, 0.052 and 0.045 % with 30, 45 and 60 cells across the broad
  wall. The settling check does not pass on these records, and the cause is not
  measured.

The calculation remains experimental on a graded mesh outside the WR-90
thru, PEC short and slab cases in the nonuniform mesh table. That battery
uses closed forms over 8.4–11.6 GHz. The project retired the replay tests for
the older transverse grading fixture and Palace magnitudes (#1388).
They provide no current accuracy evidence.
Gradients there (`eps_override`, `sigma_override`) need `normalize="flux"`.

Setup:

- Give the absorber at least 8 graded cells on each port's propagation axis;
  the calculator warns below 8. Measured for one TE10 mode in WR-90 from 7 to
  12 GHz (f/fc 1.07-1.83 empty, 1.72-2.95 with eps_r 2.598) on lambda0/20, /30
  and /40 at 10 GHz, with the port floor subtracted: at 8 cells the absorber's
  reflection stayed below -48 dB on every counted bin, mesh and fill (-31.6 to
  -47.7 dB at 6 cells, worst on the coarsest mesh at 12 GHz), and a depth in
  guide wavelengths gave reflections more than 6 dB apart across the meshes.
  Each fill's own f/fc range is the measured one: an empty guide above f/fc
  1.83, any other fill, closer to cutoff, higher modes and a mesh coarser than
  10.3 cells per wavelength in the guide's medium are not measured.
- Draw interior metal (irises, septa, posts) at the size you mean and check the
  realized planes with `realized_wall_planes()` or `fidelity_report()`; a
  symmetric opening must be representable on the grid
  (`tests/oracle/test_wr90_inductive_iris_mode_matching.py`).
- Keep slab lengths an integer number of cells and frequency points away from
  Airy reflection nulls.
- Multimode `normalize=True` is refused. With `normalize="flux"`, branches
  and T-junctions whose guide walls are drawn inside the domain need a matched
  straight-guide reference per port and far-port placement; `normalize=False`
  needs no reference. Compact arbitrary junctions are not validated.

### Coaxial port

`run()` and `forward()` coax ports are **experimental**. Experimental coax ports: same-line calculator equality, run()/forward() equality, equality of uniform and graded meshes, bottom-feed, NTFF-leakage, occupancy-gradient and moving-dimension-gradient checks define the validation scope; the antenna-level result against an independent solver is not yet shown.

One device, one coax port and no other S-port family, on a uniform mesh or on a graded one whose cells are uniform throughout the feed; face top or bottom, float32, three-dimensional second-order Yee, CPML on all six faces, no periodic axis or TF/SF. The shell needs at least one whole cell from every lateral absorber, enough axial room for the line, and an NTFF box, when declared, containing the whole port. No conformal PEC, subpixel smoothing, eps_override or sigma_override. The port fills its bore with lossless PTFE (eps_r 2.1): leave the bore empty or draw PTFE there. Any other permittivity, a conductivity, a pole, chi3 or mu_r other than 1 there is refused.

`add_coaxial_port(...)` builds a coax line, a feed with a matched load, a TEM drive and voltage planes in experimental single-device `run()` and `forward()`. `position` is the reference plane; `face="top"` or `"bottom"` selects the feed side and `pin_length` extends the pin toward the device. `run(compute_s_params=True, s_param_freqs=...)` and `forward(port_s11_freqs=...)` read S11 at that plane using the built line impedance, then renormalize it to `impedance`. The load behind the feed absorbs what the device sends back: up to 16 GHz it returns at most 0.012 of the wave on 0.5 mm cells and 0.005 on 1/3 mm (default line). The radii, `pin_length` and `impedance` are static declarations; PEC occupancy elsewhere can be differentiated. The coaxial calculators remain available with their own line layouts and limits; `compute_coaxial_line_reflection` also corrects the stray field at its open or matched end, which `run()` leaves to the stairs. The equality with the calculator named above is that of the model without this correction. With it, the reflection of an open end referred to the line's own impedance differs by 0.007 at 4 GHz and 0.010 at 6 GHz on 0.5 mm cells.

Use `compute_coaxial_line_reflection(...)` for the documented TEM-line result.
The model must contain exactly one `face="top"` coaxial port and no other port family, on a float32,
three-dimensional, second-order Yee uniform mesh with CPML of positive
thickness on every face (`cpml_axes="xyz"`) and no periodic axis. The
calculator builds the line, source, DFT planes and termination; do not
register separate geometry, RLC elements, monitors or termination helpers.
The registered port's z position, `pin_length` and `impedance` do not set the
line the calculator builds. Use `feed_impedance=` for the feed and `dut_impedance=` only with
`termination="matched"`. The calculator uses exactly twelve voltage planes.
Omit `probe_count` or set it to 12. All planes must fit between the load and the source.

A 0.635/2.055 mm coaxial line with eps_r 2.1 ended in a matched sheet with
open space behind it has an end capacitance of about 31.5 fF, giving a
physical matched-reflection floor of about -32 dB at 5 GHz, rising 6 dB per
octave and growing with the permittivity behind the end. The calculator gives
31.9, 33.7, 30.9 and 30.9 fF on 0.4, 0.36, 0.25 and 0.2 mm cells
(`tests/oracle/test_coax_matched_sheet_floor.py` checks the floor and its
slope on 0.4 mm). The
correction behind these values is measured and has no bound on its error: it
can differ more on another cell size or for other radii.

- A short and an open are held to `|Γ|` within 0.05 of 1 on the current code
  (`tests/unit/sparams/test_coaxial_line_reflection.py`).
- Use about four or more cells across the annulus; below 3.5 the result is
  reported as under-resolved.
- Gradients through `eps_scale` are checked against finite differences
  (`tests/unit/autodiff/test_coax_end_to_end_ad.py`).

#### Coaxial reflection compared with ideal loads and Meep

**Limited.** A shielded feed and CPML on all six faces were used to
repeat the 4–12 GHz comparison with 4, 6 and 9 cells across the annulus.
The count is `(outer_radius − pin_radius) / dx`. The earlier fixtures
predate all-axis absorption. The new runs used
an 8 GHz Gaussian pulse, a 20 GHz upper limit and PTFE (relative
permittivity 2.1). The radii were 0.635/2.055 mm and 0.5/2.3 mm, giving
smooth-line TEM impedances of 48.59 and 63.14 Ω respectively.

Each entry counts frequencies where the absolute magnitude error fell
from 4 to 6 cells and then from 6 to 9 cells. It rose at the remaining
frequencies. The load comparison uses 81 points at 0.1 GHz intervals.
For a nonzero reference magnitude M the error is the absolute value of
`20 log10(|S11|/M)` in dB. Use unity for an ideal short or open and
`|(R−Z)/(R+Z)|` for resistance R at smooth-line impedance Z. An ideal
match has zero reflection, so its entry uses the absolute residual
`|S11|` directly.

| Reference | 48.59 Ω line, 4→6 / 6→9 | 63.14 Ω line, 4→6 / 6→9 |
|---|---:|---:|
| Short | 81 / 46 | 81 / 77 |
| Open | 2 / 0 | 17 / 0 |
| Matched sheet | 81 / 81 | 81 / 0 |
| 25 Ω | 81 / 81 | 81 / 81 |
| 100 Ω | 81 / 81 | 81 / 2 |

Only the 25 Ω load approached its reference on both lines at every
frequency on both refinements. On the 63.14 Ω line the 100 Ω error
grew at 79 points on the last refinement despite staying below 0.36 dB
on the finest mesh. These comparisons check load calibration. They
cannot independently determine the impedance of the discretized line.
Some refinements also changed CPU platform.

For the 48.59 Ω line, compare the frozen Meep magnitudes at nine
frequencies spaced 1 GHz apart. The gap shrank at 5 of 9 points then
6 of 9 for the short, and at 3 of 9 on each refinement for the open. All 54 gaps were within 2 dB. Neither curve consistently
approached Meep. Both the simulated short and the frozen data include
numerical magnitudes above unity. The original references are in
`tests/fixtures/coax_broad_e5/` and `tests/fixtures/coax_broad_e4/`.

**Check settling separately from extraction.** On the 63.14 Ω line
the four-cell short and open returned fits but failed the −40 dB
pole-tail check at 5,500 steps (−24.98 and −31.03 dB respectively).
Those rows describe the recorded values only. The runs retained worst
tails without the per-frequency identification data needed to verify
accuracy. No three-mesh accuracy guarantee follows from this comparison.

#### Coaxial two-port calculation

`compute_coaxial_two_port(...)` drives each end of one through line in turn and
solves for the full matrix. It is validated with scope: every DUT it can
currently gate against (no load, a matched feed, a coaxial dielectric plug) is
symmetric about the axis and excites only TM0n modes, and the evidence covers
one line geometry family
(`tests/unit/sparams/test_coax_two_port_smatrix.py`,
`tests/unit/autodiff/test_coax_two_port_ad.py`). On a coarse annulus the line
attenuates in the simulation, so `|S21|` falls with frequency even while `|S11|`
referred to the built line stays small; the four-cell rule above applies to
transmission too. The separate C20 thru and bead ladder measures mesh
sensitivity against the nine-cell result. Its bead records lack settling
evidence, so the ladder gives no absolute accuracy verdict.

At a coax port, the two-port and `compute_coax_msl_transition(...)` refer their
waves to the line the mesh solves, which has the impedance of the drawn radii on
every mesh: the fill's permeability is multiplied, and its permittivity divided,
by the ratio of the drawn impedance to that of the cells' stairs.
`line_impedances` reports it (`tests/unit/sparams/test_coax_built_impedance.py`).
The microstrip port of the transition keeps its analytic Hammerstad–Jensen
impedance. S at a 50-ohm `impedance=` includes the mismatch of the drawn line,
48.6 ohm for the default radii. A through-line of the default radii reads
|S11| up to 0.029 over 2–11 GHz on 0.4 and 0.3 mm cells (**diagnostic**).

On one device, `run()` and `forward()` return coax S11 at the declared reference plane. The former
`compute_coaxial_s_matrix(...)` is removed.

### Floquet/Bloch and non-port observables

`add_floquet_port(...)` has broadside modal bookkeeping, field-dump replay, and
a test that recovers a planted reflection and transmission from synthetic waves
(`tests/unit/ports/test_floquet_s_params_contract.py`); the comparisons with the
closed form for empty space and a homogeneous slab are diagnostic scripts
(the build floquet * analytic comparison investigation). These are not a
comparison with RCWA or another full-wave solver, and there is no documented
high-level Floquet S-parameter API. Treat the result as experimental. A graded `dz`
and a plane wave are refused with it.

Just below a Rayleigh point, where a new diffraction order is about to
propagate, that order is evanescent but decays slowly and reaches the CPML. On a
periodic PEC cross lit at 30° by the oblique Bloch plane wave, the power balance
|R|²+|T|² of this lossless sheet misses 1 by up to 1.2×10⁻² with the CPML
18.6 mm from the screen; with the gap doubled it misses by 1.6×10⁻³, and the
residual falls as the gap grows (record kept with the project). For cells used
near a Rayleigh point, keep the CPML several decay lengths of that order away
from the structure, and check the result by moving it.

Sources, polarized sources, the plane wave, point probes, DFT planes and flux
monitors define no port impedance or reference plane. Check their field,
resonance, far-field or flux result directly; do not use them as ports.

### Refusals and preflight

An S-parameter request outside its calculator raises; it never returns `None`
or drops a feature:

- `run(compute_s_params=True)` accepts lumped and wire `add_port(...)`, or one
  coaxial port (experimental).
- `compute_msl_s_matrix(...)` accepts only microstrip ports.
- `compute_waveguide_s_matrix(...)` accepts only waveguide ports.
- `compute_coaxial_line_reflection(...)` accepts exactly one `face="top"`
  coaxial port within its line setup.
- `forward(port_s11_freqs=...)` accepts lumped and wire ports, on one device or
  several, or one coaxial port on one device.

Check the routing before a long run:

```python
sim.preflight_sparameters(calculator="run")
sim.preflight_sparameters(calculator="forward")
sim.preflight_sparameters(calculator="msl")
sim.preflight_sparameters(calculator="waveguide")
```

These calls check that the API fits the model, not mesh or time convergence or
accuracy. Pass `strict=True` to raise on any reported issue.

### Mixed port families — experimental

`compute_mixed_s_matrix(freqs=...)` combines lumped or wire ports with
microstrip ports on a uniform mesh. It drives each port in turn, takes the
diagonal from each family's own extractor and the off-diagonal magnitudes from
the Poynting flux on the microstrip lines and the loss in the receiving lumped
or wire port's own resistor.

| Aspect | Status |
|---|---|
| off-diagonal magnitude | experimental; its only independent internal check is reciprocity between two microstrip ports, which warns above `reciprocity_tol` (default 0.06). A model with one microstrip port has no such check, because the column driven at a lumped or wire port is refused (NaN) |
| absolute magnitude | not compared with another solver |
| off-diagonal phase | provisional: it mixes two reference-plane conventions |
| column power | an identity of the flux normalization, not a passivity check |

Neither diagonal is verified on this path. With `enforce_passivity=True` (the
default) the returned diagonal is a joint projection, not the measured value:
read `S_raw` and `passivity_correction` for what was measured
(`tests/unit/sparams/test_mixed_port_sparam.py`). Waveguide, Floquet, coaxial
and plane-wave registrations, bare sources, 0 Ω ports, mixed lumped+wire sets,
`reference_plane_cells`, lossy (`surface_impedance_f0=`) sheets, graded meshes and
subgridding are refused. The
flux channel also needs a PEC ground at `z_lo` and vertical (`component="ez"`)
lumped or wire ports.

### Coax-to-microstrip transition — experimental, diagnostic only

`compute_coax_msl_transition(...)` drives a coaxial port and a microstrip port
in turn. It is not supported (deprecated); removed after 2.3. Each call emits
`DeprecationWarning`. The coaxial line has the impedance of its drawn radii,
so its fields and both ports' waves, and with them the experimental result,
differ from those of 2.3.1. `mu_r != 1` in the coaxial line is refused.
The returned matrix is not passive: on the same run, a Poynting flux
box measures about three times the microstrip-side power that the power-wave
extraction reports, and the mechanism is unresolved (run record in
the archived investigation records; readings from
earlier attempts in that directory were taken through instrument defects since
fixed and must not be cited). The calculator therefore
refuses the matrix by default (`strict_passivity=True` raises `ValueError`);
`strict_passivity=False` returns it with a warning. For a result you can report, use the single-family
calculators: `compute_msl_s_matrix(...)` for the microstrip line and
`compute_coaxial_two_port(...)` or `compute_coaxial_line_reflection(...)` for
the coax. Gradients are not available on this path.

## Nonuniform-mesh classification

Nonuniform support is determined per combination. In particular, a graded mesh
running successfully is not evidence that an S-parameter, flux, or far-field
result is accurate.

| Combination | Status | What is documented |
|---|---|---|
| Periodic/Floquet port + nonuniform mesh | **unsupported** | Preflight or the calculation must fail. |
| Periodic xy TM illumination | **experimental** | Uniform 3D Bloch TF/SF with `polarization="p"` gives Ex, Ey, Hz at point probes in `run()` and `forward()`, and powers through flux planes in `run()`, checked on one slab (see flux monitors with oblique Bloch incidence). The angle is specified at f0. Zero uses the normal Ey line. TM Floquet-port extraction is outside this entry. |
| Periodic illumination at any azimuth | **experimental** | On the uniform 3D Bloch slab `polarization="s"` or `"p"` with `phi_deg` turns the plane of incidence about x, in `run()` and `forward()` (`tests/contracts/test_plane_wave_azimuth.py`; R and T of one slab in `tests/oracle/test_slab_at_a_fixed_angle.py`). A wave at nonzero `phi_deg` whose phases per cell along y and z, both without sign, add up to more than 0.9999 of half a wavelength is refused: at 45° it needs 2.83 cells per wavelength along the slab. Graded meshes and 2D modes refuse it. |
| NTFF + graded z | **limited** | **provisional** — a short-dipole directivity case agrees with the 1.76 dBi theory within the test's ±0.3 dB bar on one mesh (`tests/unit/farfield/test_farfield_nonuniform.py`). Other source and geometry combinations need separate validation. |
| DFT plane or full-plane flux + graded z | **experimental** | The calculation runs, but no general RF-accuracy statement is documented. |
| Finite-region `add_flux_monitor(size=...)` + graded (`dz_profile`/`dy_profile`/`dx_profile`) mesh | **experimental** | Runs on uniform and graded grids. A shared geometry resolver selects a half-open CELL window inside the physical interior; neither CPML cells nor the trailing bounding-node slot are included. Every requested endpoint outside the interior emits a clamp warning, including sub-cell overflow. Empty windows are rejected. NU selection and metre bounds use the canonical float64 node spine; area weights retain the actual per-axis cell sizes. `preflight().flux_regions` reports requested bounds and bounds on the grid and indices as metadata, separate from findings, so aligned inputs do not become strict-mode failures. `size` and `center` must each contain exactly two finite tangential values, with positive sizes. `size=None` retains the legacy full allocated plane. Tests cover physical windows/area, finite-versus-restricted integration, graded fields, and material AD through the raw port hook. These checks do not establish general RF accuracy; the normal H on a graded normal axis is weighted by the two neighbouring cell widths (#1664). See [finite flux regions](flux_regions.md). |
| TFSF + graded z | **experimental** | Only normal incidence along `+x` or `-x` (`angle_deg=0`) runs. Oblique incidence and incidence along `+z` or `-z` raise. The x axis may be graded for normal incidence: the incident line and the four boundary corrections are built on the realized x cells (primal widths for H, the mean of the two neighbouring widths for E). With no scatterer the scattered-field region reads at most 7×10⁻⁶ of the total-field peak on three x gradings (1/0.5/1 mm; 1→0.4→1 mm at ratio 1.2; a 2:1 step across the box face), as on uniform cells (rfx#2078). Oblique incidence and a closed box on a graded x stay refused. |
| Rectangular-waveguide S-matrix + nonuniform mesh (`dx_profile`/`dy_profile`/`dz_profile`) | **limited** | **validated** for the WR-90 chain battery's three DUTs (thru, PEC short, εr 4 slab; 8.4–11.6 GHz) on three graded meshes: base cells 2.54, 1.27 and 0.635 mm, a DUT region at half the base cell with ramps of ratio ≤ 1.3, and a y-graded aperture of 0.8–1.25 base cells. The reading is on `run()` with one driven port (`s_driven`) and on `normalize="flux"`. On the finest graded mesh, the absolute errors against the Airy slab solution are at most 0.0019 in \|S11\|, 0.00192 in \|S21\| and 0.01027 rad in ∠S21. The short's \|S11\| differs from unity by at most 0.000364. Column power and reciprocity pass the recorded checks. Settling is at or below −40 dB, assessed on reflection alone for the isolated short. For the thru and slab, group delay from a single least-squares fit of unwrapped transmission phase over all 17 frequencies per curve agrees with the closed form within 0.09 %. This bound applies only to the whole-band fit. All 340 graded comparisons met the absolute refinement criterion (fine change ≤ coarse change plus 0.005 in magnitude or 1° in phase). The fine-to-coarse change ratio fell outside the original [0.15, 0.70] window in 49 comparisons. A rule adopted after the run excluded 122 comparisons from the ratio check because both changes were below the corresponding tolerance. All 218 retained ratios passed. The excluded comparisons leave the local convergence order undetermined. Single-mode `normalize=True` and `normalize="flux"` run. A full-aperture guide with `boundary` omitted is **refused** (the graded mesh keeps absorbers on the transverse faces); declare the walls, e.g. `boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}`. The calculator runs the graded `run()` kernel and refuses what the graded `run()` refuses. Port injection reads the local primal cell width for its H correction and the local dual spacing for its E correction. Old boundary-cell-derived injection readings do not apply to ports inside a refined band. An analytic fixture (graded dy, ratios 1--3, relative permittivity 2 and 4) is still committed, but its gate was removed with the Palace replay (#1388), so it is not current evidence. A Palace magnitude comparison on a graded mesh was recorded earlier; its replay was removed as stale (#1388), so it is not current evidence. Other DUTs, profiles, bands and arbitrary junctions are not validated; multimode ports (`n_modes > 1`) are refused. `eps_override` and `sigma_override` differentiation is available only with `normalize="flux"`; only `eps_override` has a nonuniform AD-vs-FD regression test. Neither AD check establishes RF accuracy. Dispatch history: until #811 (fixed 2026-09-01) this API reached the nonuniform path only for `dx_profile`/`dy_profile` — a `dz_profile`-only simulation was silently solved on the uniform grid built from the scalar `dx` while preflight described the graded mesh (a dz-only mesh and the profile-less mesh, whose dt differ, 1.15 against 1.91 ps, returned bit-identical S in the negative test baseline, the wr90 dz dispatch falsifier investigation). A `dz_profile` now dispatches here under the same restrictions, and the WR-90 graded-propagation control is recorded by #1083. This is scoped evidence, not validation of arbitrary dz profiles. The path emits the same per-bin pole-tail settling witness (`settling_db`, warning above -40 dB) as the uniform single-mode path (#827 waveguide instance). Phase of a shifted reference plane: β is taken on the cells beside the measuring plane, and each plane splits its waves with its own cells (#3856). In a uniform zone of 2 mm cells on a mesh with 1 mm boundary cells, the S11 of a metal wall behind a plane shifted by 24 mm is exact on the mesh (`tests/contracts/test_waveguide_current_plane.py`). A span that crosses cells of more than one size now raises `ValueError` (`tests/unit/sparams/test_waveguide_nu_grading_zone.py`) instead of applying a single β; a fixture with a reference plane inside the graded region, and β integration over the span, are deferred to #854 item 1. This bounds one mechanism; it is not a phase validation of the path. |
| Lumped-port S-parameters + nonuniform mesh | **limited** | Single-device `forward(port_s11_freqs=...)` accepts requested bins for lumped and wire ports, including their V/I accumulators. It forms every column, one drive per port; distributed forward accepts explicit port frequencies on both meshes (`tests/unit/runners/test_forward_distributed_uniform.py::test_requested_port_fields_match_one_device_forward`, `tests/unit/runners/test_distributed_nu_ports.py::test_port_records_and_s`). |
| MSL S-matrix + nonuniform mesh | **experimental** | `mode="laplace"` has internal settled-S11 regression coverage on a graded mesh; `mode="uniform"` runs there without an S11 assertion. **diagnostic** — the stub-notch frequency over a substrate-cell ladder on a band-graded mesh is recorded (record kept with the project) and replayed by `tests/unit/nonuniform/test_msl_notch_fz_after_1213_replay.py`; it is not an accuracy statement. The experimental mode launch requires one device. |
| Coaxial port + nonuniform mesh | **experimental** | `run()` and `forward()` on one device, where the cells are uniform throughout the feed, its shield, its line and its voltage planes. S11 can be differentiated with respect to cell widths in an interior window of fixed total length clear of them; metal and dielectric edges on a moving node move with it. The coaxial calculators need a uniform mesh. |
| Lumped RLC update + nonuniform mesh | **limited** | R/L/C ADE elements participate in the field update. Material gradients through `eps_override` and `sigma_override` are implemented on graded meshes containing lumped RLC elements. On one device `forward(rlc_values_override=...)` and `forward(mu_r_override=...)` differentiate R, L, C and the permeability array. On a board with one port, S11 gradients at 4 and 8 GHz by each agree with a central difference and with a record 1.5 times as long (`tests/contracts/test_graded_forward_overrides.py`). Several devices refuse both; requested-frequency port extraction has the scope stated above. |
| Multi-band graded mesh (fine bands on **z, x or y**, unequal sizes allowed, ratio <= 1.4) | **limited** | The mesh and solver have bounded evidence, not port, flux or far-field validation: energy, transition reflection, round trip, order and gradients on z; cavity accuracy, transition reflection and band-width gradients in-plane. Bands narrower than two cells, absorbers next to the grading, and in-plane ports or plane waves are not covered. See [Multi-band graded mesh](#multi-band-graded-mesh) below; the time step still follows the smallest cell. |
| Volumetric PEC scatterer + nonuniform waveguide | **experimental** | The device/reference handling is regression-tested, but no RF validation is documented for arbitrary iris, post, septum, branch, or T-junction geometries. The REALIZATION changed at 2.0 (#931): a PEC volume realizes its walls at the node planes nearest its drawn faces (drawn and realized extent agree when both faces lie on node planes, and preflight reports each off-node face); the regression test behind "regression-tested" solves the iris live and holds no frozen fixture. No accuracy claim moves with them, because this row makes none. |

### Multi-band graded mesh

**What is covered.** A graded profile with fine bands along z, x or y, in any
order, with every adjacent cell ratio at most 1.4, as one step or as a ramp.
`rfx.make_band_profile(edges, cell_sizes, max_ratio=1.4, protected=...,
boundary_cell=...)` builds one: every interface on a node plane, every
adjacent ratio within the cap, and the cells summing exactly to the declared
length (`tests/unit/nonuniform/test_band_profile_builder.py`). The builder
guarantees the mesh, not the accuracy of a result on it.

**The ratio warning.** Above 1.4 on any axis (`dx_profile`, `dy_profile`,
`dz_profile`) the mesh still runs; `Simulation(...)` warns and preflight adds
`nu_grading_ratio_beyond_validated_cap`. Both are advisory.

**What the checks show.** The checks run in closed PEC boxes, except the
gradient check on the profile vector, which has an absorber and compares no
field. Results: record kept with the project; shortened arms of the energy, single-transition, AD and order checks are re-run by
`tests/unit/nonuniform/test_multiband_nu_envelope.py`, and the full arms are named below.

- *Energy.* The discrete energy of a lossless graded box stays bounded over
  10^6 time steps, in 1-D and 3-D (`tests/unit/nonuniform/test_multiband_nu_envelope.py::test_fs1_full_1e6_1d`,
  `::test_fs1_full_1e6_3d_pb`).
- *Reflection at a transition.* Each transition reflects at the level an exact
  discrete scattering-chain model predicts, and the level falls as
  (cell / wavelength)^2, 12 dB per doubling of the resolution. At ratio 1.4 and
  30 fine cells per wavelength it is about −54 dB (record kept with the project;
  the transition at the cap is judged against the chain model by `::test_fs2_single_transition_at_cap`). A fine band between
  two transitions reflects as the sum of the two: at most twice one transition,
  oscillating with the band width (bands of 2 to 64 cells checked,
  `tests/unit/nonuniform/test_band_builder_chain_model.py`). Quote the
  law, not one dB value: it depends on the resolution.
- *Round trip.* A wave crossing up and back down the grading keeps its amplitude.
- *Order.* The resonance of an empty PEC cavity graded along z at ratio 1.4
  converges at second order, as on a uniform mesh, with an error about 1.6 times
  the uniform mesh's at the same fine cell
  (`tests/unit/nonuniform/test_multiband_nu_envelope.py::test_fs4_supraconvergence_full`).
- *In-plane.* With fine bands on x and y, a cavity frequency agrees with its
  closed form, and the transition reflection follows the same law on x and y
  as on z. At ratio 1.4 on x and y, the transition reflection stays inside the
  same window as on z, and an air-filled PEC cavity graded on x and y converges
  at second order (error at most 1.2 times that at 1.3) with its energy bounded
  over 10⁶ steps.
- *Gradients.* `jax.grad` with respect to layer thickness, permittivity, band
  width (x, y, z) and band position (x) agrees with central finite differences
  within their own error, with the time-step dependence included. The thickness
  gradient of a resonant DFT power is not verified.

**Not covered.**

- *Grading next to an absorber.* No check measures accuracy with an absorber
  present. Preflight emits `nu_grading_reaches_absorber` when an axis grades
  within the absorber's layer count; keep that many cells next to the absorber
  uniform, or close the face with PEC or PMC. `make_band_profile(...,
  boundary_cell=dx)` fixes only the two end cells, so it still draws this advisory on
  an in-plane absorbing face.
- *Time step.* The time step follows the smallest cell everywhere. A fine band
  buys cells, not time steps; local time stepping is not implemented.
- *Ratios above 1.4* on any axis are flagged, not validated.
- *In-plane:* the round trip; E along the graded axis; a dielectric fill and
  materials across a transition; ports, plane waves, absorbers and waveguide
  results on an in-plane graded mesh.
- *Results.* None of this says an S-parameter, flux, far-field or port result on
  a multi-band mesh is accurate; each keeps the status of its own row above.
- *Convergence on a loaded structure.* On a dielectric-loaded microstrip-class
  structure the resonance did not move monotonically with the mesh, and whether
  it converges to the physical answer is not settled (record kept with the project;
  the non-monotone ladder is pinned by `tests/unit/misc/test_ladder_guard.py`). Show convergence on your
  own geometry; the project's ladder check, tested there, catches a mesh ladder read across a turn.

## Interpreting output and warnings

- A preflight pass checks compatibility; it is not a convergence study or an
  external-solver comparison.
- A warning or reliability mask identifies a result that should be excluded or
  investigated. Its absence is not an accuracy guarantee.
- Touchstone, HDF5, CSV, JSON, and plotting helpers preserve or display a result;
  they do not change its support status.
- Reports should state the API, source or port family, mesh type, frequency and
  geometry range, normalization, git SHA, and the cited comparison metric.
- Before using a result outside a listed range, repeat mesh/time convergence and
  compare against an analytic or independent solver reference suitable for that
  configuration.

Uniform single-device Bloch plane waves support incidence-angle gradients and angle batches through `forward(tfsf_angle_override=)` (degrees, fixed carrier f0); normal incidence, Method B, closed boxes and graded meshes refuse this override.

| Path | Cell time-step restriction |
|---|---|
| Subgridded | ε·μr < 1 is refused conservatively where it is below the fine-grid threshold (0.9801 at the default step), including coarse cells; the refusal says “conservative on this path” for coarse cells. |
| Conformal `cut_cell_floor` | ε·μr < 1 is refused, conservatively; the refusal says “conservative on this path”. |

The eager `SParamProbe` updates, `extract_s_matrix`, `extract_s_matrix_wire`,
`probe_loop`, `UniformSlabPorts.update`, `update_floquet_dft` and
`update_overlap_dft` accumulate directly; `Simulation.run()` and
`Simulation.forward()` use compensated port-spectrum accumulation.
Compensated accumulation is verified on CPU and on an RTX A6000
(2026-12-09, float32, JAX 0.10.2): the accumulator controls passed 14/14 and
the live wire forward route passed 1/1 exactly; time and peak memory
against the direct sum were 0.989 to 1.011 and 1.000 (bar 1.05).
Measured in float32 on JAX 0.10.2 CPU, driver-vs-eager dump parity
max|S_driver - S_eager| was 1.25e-7 (lumped) and 2.17e-7 (wire), both
well below the 2e-3 parity bar. Active-case `Result.s_params` movement
max|S_compensated - S_direct| was 5.96e-8 to 3.13e-7 across measured active
lumped, wire, voltage-lock (uniform/graded wire/lumped), and no-RLC
golden-forward cases.

## NTFF model-tail witness

A passing probe can miss a mode that radiates into the requested direction.
In the run report, `NTFF box` marked `covered` means the drive had time
to reach the box. The probe status applies to the recorded probe signals.

For a field verdict, declare `NTFFWitness` before the run and inspect
`compute_far_field(...).witness` at the requested bin and direction.
The E test compares the norm of the two polarization bounds with 1% of
the complex field vector norm. A missing entry or a `None` witness means
**cannot judge**. `compute_far_field_jax` returns no tail verdict, even
with projection records. `compute_rcs` applies the check to
`monostatic_rcs` by itself and reports it in `settling_witness`; its other
angles and `scattering_response` receive no verdict.

The optional `NTFFWitness` declaration is **experimental** on concrete,
fixed-length uniform and graded runs with an analytic source
end (SinSquaredPulse or GaussianPulse with its envelope bound). Forward,
multi-process and subgridded runs refuse the declaration. On several devices of
one process, each step exchanges the surface samples and projects whole faces in
the order one device uses; the time record is split over the devices, and
admission counts the padded operands, the exchange and the record. The match
with one device is checked on two and three simulated CPU devices. Topology optimization
also refuses it because its objective receives a forward result. Design
export and `ntff_sweep` refuse an active witness because they cannot
preserve the selection and its projection records. The witness records
only the selected frequency bins and (theta, phi) pairs. Before stepping,
admission checks the larger of two estimates against IDENTIFY_MEMORY_BOUND_BYTES.
Setup includes the retained weights and workspace for constructing one face.
Judging includes the weights, the drives, the records (two where a reference
run is subtracted), a double-precision copy of one bin's record, and the
largest pencil stage or, if larger, the subtraction, DFT replay or filtering.
These estimates cover array storage and exclude compiler and runtime overhead.
They do not cover the time-stepping run, which carries the record as well: on
the CPU, a 256 MB record raised the peak memory of the process by about 630 MB
over the same run without a witness, where the estimate is 290 MB.
Float64 compact-dipole reproduction on both grids and
synthetic exact-tail and named-refusal cases have regression coverage in
`tests/unit/farfield/test_ntff_tail_witness.py`.

Each E direction receives its own verdict. Power and directivity require the
full angular grid. The witness bounds the tail of the identified in-band model,
conditional on the structure being passive once the source is off. Growing poles
are clamped unless the record needs their growth: the largest per-channel rise
in relative fit error must stay within tau_fit = 1e-2, individually and jointly.
Both windows contribute their mean and per-pole Abel/direct bounds; the larger
bound per channel is propagated to E, power and directivity. Content not
identified, including content above the decimated edge f_e, may change the
reported bin: full-bin convergence is not certified.

Missing source-end or echo evidence, failed reproduction, required growth,
nonseparable fits and insufficient records produce `cannot judge`. Float32
records retain their fixed reproduction threshold.

**A passing probe does not vouch for the far field.** On a synthetic 9 x 12 mm
patch over a grounded slab, with the probe near a node of the slowly decaying
mode, the probe's remaining share at 6 GHz was 20 to 41 times smaller than the
change of the broadside field when the record was doubled from 14 to 28 ns, on
meshes of 0.75, 0.5 and 0.375 mm. Moving the box half a wavelength away from
the structure left the ratio at 29 to 36. Declare the witness instead of moving
the box. This is one structure and one direction.

With an 8 ns record of the same patch the probe passed on all three meshes, at
nine bins from 4 to 6 GHz, while the broadside field was still up to 2.1, 1.2
and 1.5 % away from its value at 28 ns (over 1 % at 3, 1 and 2 bins). The
witness answered "cannot judge" at every one of those bins and accepted 1, 1
and 2 of the others. At 14 and 16 ns it accepted all nine bins on every mesh,
where the field was within 0.031 % of the 28 ns value and the bound was at most
0.86 %.

At 7 GHz, the in-band bounds covered the short-to-long change for a
three-dimensional vacuum dipole on all three meshes. All six zero-charge
records qualified. The fit test refused all 54 distinct growing-tone
injections. These include the six baseline cases. No growing injection was
accepted, so coverage of an accepted growing case remains untested. In a PEC
box with a small opening the bounds covered the measured changes and no short
record qualified, because the box was still ringing at 7 GHz. With a wider
opening the shorter record was refused and the doubled one qualified, on a
uniform mesh and on one graded across the opening. These measurements do not
validate arbitrary scenes or bound unidentified modes.

**Cost, and what it means for power and directivity.** On a 37 x 37 x 37 cell
scene with one bin, on four CPU cores, time per step rose by 7 to 9 % for one
direction, 35 % for eight and 48 % for 64. The far-field call, 0.3 s without
the witness, took 1.3, 4.2 and 19 s for 1, 8 and 64 directions after 2048 steps,
and 6 and 28 s for 1 and 8 directions after 6144 steps. The run was refused
before its first step for 64 directions at 6144 steps, and at both lengths for a
full 37 x 48 angular grid. That is the pattern of 3 mm cells and a 10 GHz band;
the memory also depends on the duration of the record and on the band. Power and directivity are judged only when every
angle of the output grid is declared, so on a fine angular grid they have no
verdict: declare the directions you read and take the E verdicts there.

A Gaussian pulse drove a short z-directed current element in vacuum.
At 7 GHz we normalized |Eθ| to its value at θ = 90° and compared it
with sin θ from 10° to 170° in 5° steps at φ = 0.2 rad. For uniform
mesh spacings of 3, 1.5 and 1 mm the largest differences were about
0.234, 0.061 and 0.028 dB, consistent with second-order convergence.
At 1 mm the unnormalized |Eθ| at 90° was about 0.0122 dB above the
closed form. This single-frequency diagnostic skipped preflight and
has no per-direction tail verdict.

## Features admitted on several devices

These three declarations run on several devices on both meshes. Their
combination limits are in the rows for the sheet (`_thin_conductors/surface_impedance`),
the microstrip port (experimental eigenmode requires one device) and the lumped elements above.

| Feature | `run(devices=...)`, uniform mesh | `forward(distributed=True)`, uniform mesh | `run(devices=...)`, graded mesh | `forward(distributed=True)`, graded mesh |
|---|---|---|---|---|
| `surface_impedance_f0` | admitted | admitted | admitted | admitted |
| `add_msl_port` | admitted | admitted | admitted | admitted |
| `add_lumped_rlc` (R and series RL) | admitted | admitted | admitted | admitted |


### Distributed gradient witnesses

These checks use `forward(eps_override=...)` on one and two logical CPU devices.
Each model varies one real relative permittivity, so a unit JVP gives the full
derivative of each output with respect to that parameter. Each frequency must
have a finite, nonzero derivative. Its change on extending the record must
stay within 1% of its shorter-record magnitude. At every length the two-device
derivative must agree with one device within 1e-4 of the one-device magnitude.

| Output | Record lengths in steps | Scope |
|---|---|---|
| [Complex S11](../../tests/contracts/test_distributed_port_gradient_witness.py) | 288 against 432 and 576 | One lumped port or one wire spanning both slabs in a lossy fill. Each complex derivative is compared directly. |
| [Complex Eθ and Eφ](../../tests/contracts/test_distributed_radiation_gradient_witness.py) | 384 and 512 against 768 | Each polarization uses its own peak over a 19 × 36 angular grid in each bin. |
| [Radiated power and peak directivity](../../tests/contracts/test_distributed_radiation_gradient_witness.py) | 384 and 512 against 768 | Full-sphere integration and sampled peak directivity in dBi from the JAX fields. Concrete values are checked against the antenna and directivity readers. The NumPy readers themselves are outside the differentiation. |
| [Plane flux](../../tests/contracts/test_distributed_radiation_gradient_witness.py) | 384 and 512 against 768 | Signed y-normal flux through a plane crossing both slabs. |

The radiation case uses a short CPML and a near-field surface close to the
source. The port cases use a coarse grid. These checks establish sensitivity
to record length for these discrete models only. They leave absolute RF
accuracy, arbitrary designs, other derivative paths and GPU results open.

## Saving and resuming a simulation

`rfx.resumable` saves fixed-length, single-device `forward()` and `run()` solves on
uniform and graded grids. Call `prepare` with a positive Python integer
`total_steps`, the entry name and the ordinary request options. Use `initialize`
once, then `advance` and `save_segment` for each interval. The last interval
stops at `total_steps` even if only one step remains. Each commit records the
fields, accumulators and interval data. In a new process, prepare the same
request, check the directory with `read_manifest`, then continue from
`load_segment`. After the last step, `finalize` assembles the ordinary result
without replaying earlier steps. On the CPU backend it equals the
uninterrupted solve bit for bit. `prepare` refuses every other backend: on
one GPU the interval program rounds differently from the uninterrupted one
(measured field differences near 1e-5 of the peak, with default and with
deterministic XLA ops), so it is not the same solve bit for bit.

**Covered**

- Use a 3D Yee grid with `mode="3d"`, `solver="yee"`, `stencil_order=2`,
  `precision="float32"` or `"float64"`, `interface_eps="sampled"`,
  `pec_occupancy_model="edge_keep"` and `snap="strict"` or `"declared"`.
  Set `freq_max`, `domain` and `dx` as for an ordinary solve. The mesh may
  be uniform (including padded fields) or graded in z only (`dz_profile`).
  Leave `dx_profile`, `dy_profile`, `dt`, `dt_min_cell` and
  `nominal_profiles` unset. `float64`, `snap="declared"` and periodic z are
  compared on a uniform grid through `run()`.
- Use PEC on all faces, CPML on all faces, or PEC on x and y with periodic z.
  Use `cpml_kappa_max=1.0` and 4 or 16 CPML layers (the default is 16).
  Without CPML the stored layer count is zero. Leave face thicknesses unset
  and conformal faces off.
- Use `add` with a `Box` and a named material, including PEC. Both
  `add_material` and library materials support real scalar `eps_r`, `sigma`
  and `mu_r`, `chi3=0` and lists of scalar `DebyePole` or `LorentzPole`
  records, including mixtures and Drude poles. For `add_thin_conductor`
  use a planar `Box` with `sigma_bulk >= 1e6` S/m, `eps_r=1` and
  `surface_impedance_f0=None`. The PEC sheet ignores `thickness`.
- Use `add_source` for an `ez` point source with `field` or `current`
  amplitude, or `add_port` for an excited `ez` lumped or wire port.
  `add_polarized_source(polarization="ez")` stores the same point source.
  Leave `allow_in_absorber=False`, `radius=None`, `terminates` empty and
  reference planes unset. Port direction may be unset or `"-x"`.
- Use `add_probe` for `ez` outside the absorber with `allow_in_absorber=False`,
  `add_dft_plane_probe` for a full x-normal `ez` plane,
  `add_flux_monitor` for a full x-normal plane with `size=center=None`,
  `dft_window="rect"` and `dft_window_alpha=0.25`, and `add_ntff_box` for NTFF.
  Positions, dimensions, waveform samples and frequency bins are model data.
  A continuation reuses the samples fixed by `prepare`, including on graded meshes. To change
  the drive, prepare a new solve. Opaque callbacks are for in-memory use only.
- Both entries use one device (`devices=None`, or for `run()` a single
  device in a list or tuple), `exchange_interval=1`, `subpixel_smoothing=False`,
  `snapshot=None` and `ringdown=None`. Ordinary `checkpoint` and
  `skip_preflight` handling applies. The fixed duration takes precedence
  over `num_periods`.
- For `forward()`, use `distributed=False`, `gradient="autodiff"`,
  `emit_time_series=True` and `design_box_holds_ports=False`. Leave
  `checkpoint_segments`, `checkpoint_every`, `tfsf_angle_override`,
  `pinned_sheet_layout` and `rlc_values_override` at `None`. You may set
  `port_s11_freqs`. Use `n_warmup=0` on uniform grids. Graded grids allow
  one global cut with `0 <= n_warmup < total_steps`.
- For `run()`, use `compute_s_params=False` with ports. Ordinary single-drive
  handling applies without ports. Use `until_identified=False`,
  `decay_check_interval=50`, `decay_min_steps=100`, `decay_max_steps=50000`,
  `decay_energy_consecutive=2`, `decay_monitor_component="ez"`,
  `flux_env_checks=4` and `conformal_min_weight=0.1`. Leave `until_decay`,
  `decay_monitor_position`, `radiated_flux_box`, `conformal_pec`,
  `s_param_freqs`, `s_param_n_steps` and `report_every` at `None`.
  `report_label` only labels progress reports.

For `forward()`, put all overrides in `parameters`. If `parameters` is
omitted or `None`, override keywords become the parameters. Both grids
accept `eps_override`, `sigma_override`, `pec_mask_override`,
`pec_occupancy_override` and `design_eps_override`. Uniform grids also
accept `mu_r_override` and `design_occupancy_override`. Pair `design_box`
with exactly one design override. Ordinary restrictions still apply.
Save the forward-mode tangent (JVP) with its parameter direction and resume
with the same direction. The boolean PEC mask has a `float0` tangent.
Reverse mode (VJP, `jax.grad`) raises `UnsupportedPersistedVJPError` for
in-memory and saved segments.

**Preparation refusals**

`prepare` refuses every other declaration, option value and material
property by name before any field step. Common refusals include the following.

- Floquet, waveguide, coaxial and microstrip ports, wire reference planes,
  passive loads, lumped RLC, TF/SF, other polarizations, magnetic sources,
  vector probes, cropped DFT planes and current-moment monitors.
- Pinned sheets, wall loss, sub-threshold and surface-impedance sheets,
  nonzero Kerr `chi3`, other nonlinear terms, anisotropic or tensor materials,
  spatial pole maps and relative pole strengths.
- Any backend other than CPU, the automatic mesh (`dx=None`), ADI,
  refinement, subgrids, PMC,
  other mixed boundaries, fourth-order
  stencils, mixed precision, subpixel smoothing, distributed execution,
  snapshots, early stopping and segmented checkpoint controls.
- `n_steps`, unknown keywords, fixed override keywords alongside any explicit
  parameter mapping (even `{}`), and any non-`None` `design_sigma_override`.
  `run()` refuses parameter mappings and forward overrides. One-cell lumped
  ports on either grid and uniform Debye or Lorentz media refuse nonempty
  parameters, including implicit override keywords.
- Dynamic keys outside the override list, including time step, DFT frequencies
  and probe weights, and parameter leaves that feed no step operand.
  Content binding rejects traced values, object arrays and objects without
  a canonical descriptor.
- Unknown measurement owners and carry keys, including unsupported
  `waveguide_port_accs`. Ordinary dispatch must reach one supported scan.
  Preparation rejects a change of lane, multiple drives, reporting that skips
  the supplied result, or failure to stage one step kernel and one result
  assembly.

**Saving and loading** require reproducible inputs. Use `GaussianPulse`,
`ModulatedGaussian`, `CWSource`, `DelayedGaussianPulse` or `TableWaveform`.
A `CustomWaveform` wrapper must itself contain a reproducible recipe.
Opaque source or port callables can run in memory, but `save_segment` raises
`UnsupportedOpaqueSourceError`. In ordinary and resumed solves,
`TableWaveform` rounds `t / dt` to the nearest index with ties to even and
returns zero outside the table.

Resume requires the same model, grid, drives, measurements, duration, rfx
source and version, JAX, jaxlib and NumPy versions, XLA flags, x64 and matmul
precision settings, backend, platform version, device kind, process count
and CPU model on CPU hosts. A mismatch raises `BindingMismatchError`.
Changed parameter values raise `ParameterMismatchError`. A changed or
omitted saved direction raises `TangentDirectionMismatchError`.
