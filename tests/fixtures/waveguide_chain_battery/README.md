# waveguide_chain_battery — fixture JSON schema

Four historical battery artifacts live in this directory, one per pre-declared run, and they share this schema.
The cell-only live reference from #1012 is documented separately below.
The separate `closure_witness.json` is documented below.
`enforcement_931_realized_pec_forward2_run369367259427.json` stores the
schema-4 enforcement verdicts and pinned thresholds.

| file | `schema_version` | port | shift pair |
|---|---|---|---|
| `fixture.json` | 1 | transverse eigenproblem on N+1 cells for an N-cell guide (`fc_port_hz` 5.877188 / 6.204954 / 6.378004 GHz) | `half_turn_pair` (0.03048, 0.08890) |
| `fixture_guide_cell_aperture.json` | 2 | corrected: the guide's own N cells (`fc_port_hz` 6.523901 / 6.548821 / 6.555060 GHz) | `sign_discriminating_pair` (0.02540, 0.09906) |
| `fixture_v18_close.json` | 3 | same corrected port; 18 cells bit-identical to run 2's | `sign_discriminating_pair` (0.02540, 0.09906) |
| `fixture_931_realized_pec_forward2_run369367259427.json` | 4 | same corrected port; realized PEC edges in the device lane | `sign_discriminating_pair` (0.02540, 0.09906) |

`fixture.json` is frozen: it is the record of a port that no longer exists and is neither
edited nor re-pinned. `fixture_guide_cell_aperture.json` is the record of run 2 as measured
(float32 primary on every lane). `fixture_v18_close.json` is the historical run-3 record (cleaned copy: one string value changed; original bytes are in git at 647262587), with contract criterion 1
(forward identity) and 3(a) (AD-vs-FD) read under x64 on the `normalize="flux"` lane per the
v1.8 closing declaration, the float32 reading stored beside the x64 one on every leg, and the
pre-declared zero-derivative leg carried as `report_only`.

`fixture_v18_close.json` was measured under the sigma=1e10 device cell-fill operator;
it is preserved unchanged and superseded because the device lane now applies realized PEC edges.

The historical schema-4 reference is `fixture_931_realized_pec_forward2_run369367259427.json`,
a cleaned copy of run **369367259427**, commit `6df7ccaf`,
schema 4, predeclaration `bcce73c9`. The filename identifies the realized-PEC
operator, admissible second-order forward eps stencil, and source run. Its 18 cells,
14 AD/FD legs and 178 verdicts recompute as **102 pass / 76 report_only / 0 fail /
0 not_interpretable**. Its shift-sign control remains in
`tests/oracle/test_waveguide_chain_battery_v18_close.py`;
the live cell, plane-shift and AD-vs-FD tests check physics directly. Historical
schema 1–3 artifacts retain their original records.

Provenance caveat: the supplied JSON records `provenance.run_id` as
`UNSET-see-log-filename` and `jax_default_backend` as `cpu`; the lab's private records
supply `369367259427`. These original fields are preserved,
not silently repaired. The ingest does not establish a GPU live-test pass.
SHA-256 of the cleaned copy: `d5a912789c0699cb33f3463f76dba3c594f2405d51edbf07d28655efc6fe3593`; only two string values changed, and the original bytes are in git at 647262587.

**Open item — slab coarse/flux drift:** against historical `fixture_v18_close.json`,
`max|S_new - S_old| = 1.0422476162860573e-5` (S11, 8.4 GHz). This was not
pre-declared and remains unexplained: 2.08 times the `5e-6` envelope, though below
the unchanged `1e-4` live gate. A passing live comparison does not explain this
historical delta and must not justify widening either value.

All four battery artifacts are written by the measurement driver
`tests/_waveguide_fd_samples.py` (one JSON per case persisted as it
finishes, then assembled). `fixture.json` is read by
`tests/oracle/test_waveguide_chain_battery_closure.py` and
`tests/unit/sparams/test_waveguide_reciprocity_advisory.py`; the schema-4
`fixture_931_…` file (through `tests/_waveguide_chain_battery_enforcement.py`) and
`fixture_live_cells_20261227.json` by `tests/oracle/test_waveguide_chain_battery_v18_close.py`;
`fixture_v18_close.json`, `fixture_guide_cell_aperture.json` and `fixture_1012_…` are records no test
reads. The former schema-1
and schema-2 replay modules are no longer in this tree. Each run's pre-declaration
and the builder `tests/_waveguide_chain_battery_fixture.py` were committed first (PR #861 for
run 1, PR #891 for run 2, the closing note at `10b39787` for run 3, and the amended
parent declaration at `bcce73c9` for run 4) so that every tolerance, position and drive setting provably predates
that run's first measured S-parameter. This file fixes the schema the measurement writes, so
the writer and the replay gate cannot drift. Gate arithmetic shared by the writer and the
replay: `tests/_waveguide_chain_battery_gates.py`.

## Live cell reference

`fixture_live_cells_20261227.json` is the reference for the CPU and GPU live **cell** comparisons. The port
splits its waves at the measurement plane, where the magnetic field is the mean of two samples half a cell away;
that mean now counts as cos(βΔx/2) of the wave (rfx#3851). All 18 cells were measured again. Largest
|S − closed form| over the band, previous → new:

| Case, normalization | coarse (9 cells) | mid (18 cells) | fine (36 cells) |
|---|---|---|---|
| empty guide, false | 0.0933 → 0.0933 | 0.0228 → 0.0228 | 0.0057 → 0.0057 |
| empty guide, flux | 0.0933 → 0.0933 | 0.0228 → 0.0228 | 0.0057 → 0.0057 |
| PEC short, false | 0.1017 → 0.0875 | 0.0253 → 0.0214 | 0.0063 → 0.0053 |
| PEC short, flux | 0.0929 → 0.0875 | 0.0230 → 0.0214 | 0.0057 → 0.0053 |
| slab, false | 0.2812 → 0.2771 | 0.0570 → 0.0549 | 0.0138 → 0.0131 |
| slab, flux | 0.2771 → 0.2771 | 0.0555 → 0.0549 | 0.0134 → 0.0131 |

In the empty guide the largest |S11| with `normalize=False` falls from 0.0166, 0.0041 and 0.0010 to 9e-6, 7e-7 and
8e-7; its largest entry above is S21, whose phase follows the mesh. What remains falls about with the square of the
cell. The closed forms use the continuous phase constant for every case; `cell_provenance` holds them, with the
largest difference between the new and the previous cell. Geometry, meshes, time steps, record length and preflight
codes are unchanged. The cells were measured on a Mac CPU. The previous record, `fixture_live_cells_20261226.json`, is
in the history of the repository. A null `settling_db` is a record witness that returned NaN (cannot judge).
SHA-256: `89434ebe3ae533820f5f5d00793ef567b4e9e1179bfd631ac11e450a10755de0`.

## #1012 live cell record (no longer read)

#1012 samples the magnetic CPML profile at the Yee half cell; the empty guide's worst
reflection at the fine rung falls from −42.8 dB to −55.8 dB, and every thru/short cell moves
by up to 0.029. The slab cells are re-frozen from VESSL 369367264100 (arm B, commit
31531379, which contains #1213 and #1012). Their distance from the Airy reference at fine /
mid / coarse (false normalization) is 0.0149 / 0.0607 / 0.287; the record they replace was
0.101 / 0.232 / 0.581.

`fixture_1012_cpml_half_cell_run369367264100.json` was the reference for the
CPU and GPU live **cell** comparisons until 2026-12-26. It uses the distinct schema
`rfx.waveguide_chain_battery.live_cells`, version 1: `fixture` holds the unchanged
geometry, `cells` holds all 18 comparisons, and `cell_provenance` records each
old/new source and max complex A−old-frozen, B−old-frozen and B−reference distance.

The 12 thru/PEC-short cells and their provenance are retained exactly from
the record at `5e86eb5`, measured in VESSL **369367264028**
(arm B, commit `c0d2cfd035471768a0a8ad374110041afa205e00`). The six slab cells use
arm B of VESSL **369367264100**, commit `315313793ae4c96c8e27af4eb48e3517db078082`;
its comparison arm A was `1f7204630c8b83cf6b4530fdd45cc52353d699a6`.

Replacement cells use the saved S matrices, grid values, preflight codes and
settling dB. Preflight entries contain only `code`, because that is what the
capture saved and the live comparison reads. Uncaptured warning text, settling
records and other historical fields are not relabeled as new measurements.
All retained fixture files remain unchanged; the previous live-cell record is
archived byte for byte at the path and commit above. Historical enforcement
hashes, tolerances, AD/FD, ladder and plane-shift replay records also remain unchanged.

The source run used `_measure_cell(dut, rung, lane)` in
a test module since removed (it remains in this repository's history) for all three rungs and both
normalizations. The new record stores source JSON hashes and per-cell run IDs
and commits; its filename names the run supplying the six replacement slab cells.
SHA-256: `90ac2c88a7686baa888f9b7de5f0d145a81e89d3d153a25a235bf45e463ee74b`.

Units: metres, hertz, seconds, S/m, decibels, degrees. Complex values are written as
`[re, im]` pairs. Every measured number carries the provenance block that produced it.

## Top level

| key | type | meaning |
|---|---|---|
| `schema` | string | `"rfx.waveguide_chain_battery"` |
| `schema_version` | int | starts at 1; bump on any key change. 1 = run 1 (`fixture.json`), 2 = run 2 (`fixture_guide_cell_aperture.json`, which adds `shift_pair_name`, `supersedes` and `supersedes_reason`), 3 = run 3 (`fixture_v18_close.json`, which adds `primary_precision`, `forward_identity_float32`, `ad_vs_fd_float32`, `zero_derivative` and `report_only_reason` on the AD legs, `base_precision` / `shift_precision` and `gradient_invariance_x64_base` on the plane-shift legs), 4 = the realized-PEC / forward2 run (adds stencil and full-array FD validity records; removes the lossless PEC eps magnitude family). From 3 on, `tests/_waveguide_chain_battery_gates.py::X64_DECLARED_LANES` names the lanes whose criterion-1 / 3(a) readings are x64; a leg on such a lane without `primary_precision == "x64"` recomputes as `not_interpretable` |
| `predeclaration` | string | path of the design note, plus its commit sha in `predeclaration_sha` |
| `predeclaration_sha` | string | the commit the note was read at — the version of the note that was binding when the run started; it predates `provenance.commit` or equals it (run 3: the note's last pre-run revision IS the run commit `f914a7ca`; the note's earlier commits and one post-start edit are listed in its section 6) |
| `shift_pair_name` | string | schema_version ≥ 2 only: which named pair in `tests/_waveguide_chain_battery_fixture.py::_K_SHIFT_PAIRS` this run's `reference_planes_shifted_m` realizes. An artifact without the key resolves to `half_turn_pair`, so the builder guard keeps binding for both files and cannot silently accept a third pair |
| `supersedes` | string | schema_version ≥ 2 only: path of the artifact this one replaces |
| `supersedes_reason` | string | schema_version ≥ 2 only: one line saying why, so a reader who opens either file is told which is live |
| `generated_at` | string | ISO-8601 UTC |
| `provenance` | object | see below |
| `fixture` | object | the constants of the builder, restated for the record (see below) |
| `cells` | array | one entry per (dut, dx, lane) — see below |
| `ladder` | object | per-observable ladder results, witnesses and interpretability verdict |
| `plane_shift` | object | leg (b): rotations and gradient invariance / covariance |
| `ad_vs_fd` | array | leg (a): one entry per (dut, objective, theta_kind, lane) |
| `referee` | object | leg (d): PEC-short bounds and slab-vs-Airy per rung |
| `physics_gates` | object | column power, magnitude and complex reciprocity, power closure |
| `port_cutoff` | object | report-only mechanism witness: the port config's `f_cutoff` (the β / Z_TE the extractor uses) against the guide's cutoff fitted from the thru's S21 phase, per rung and lane (see below) |
| `legs_rung` | string | the rung the AD/FD and plane-shift legs ran at (`"fine"`, the claims rung) |
| `readme` | string | this file's path |
| `section_4_falsifier` | object | schema_version ≥ 3, when the run's VESSL YAML ran the ad_fd stage a second time with `RFX_CHAIN_PRIMARY=float32` (the closing pre-declaration's section 4): attached by the pin step from the lab's private records — `n_legs`, `n_red`, `red_keys` (must equal run 2's 9), per-leg `{primary_precision, verdict, rel, g_ad, g_fd, forward_identity_max_scaled_diff, forward_identity_pass}` and the stage's provenance; the replay compares it leg by leg with the `ad_vs_fd_float32` readings on the primary legs |
| `pins` | object | written by the pin step (`--stages pin`): `gradient_invariance_envelope` / `gradient_invariance_gate` (quantum 1000), `richardson_quantum` (100 for magnitudes, 10 for degrees), `monotone_quantum` (100), `policy` |
| `verdicts` | object | per gate: `"pass"`, `"fail"`, `"report_only"`, `"skipped"`, `"not_interpretable"` |

Nothing under `verdicts` is derived by the replay test from the numbers alone; the replay test
recomputes each gate from the stored values and compares with the stored verdict, so a
disagreement is itself a failure.

## `provenance`

| key | type | meaning |
|---|---|---|
| `commit` | string | rfx commit sha the battery ran at |
| `run_id` | string | the VESSL run id (`vessl run ...` number) or the GitHub Actions run id; `"local"` only for a developer dry run, which is never claims-bearing |
| `run_lane` | string | `"vessl"`, `"ci-fast"`, `"ci-slow:<shard>"` or `"local"` |
| `wall_time_s` | number | whole-battery wall time, the number that decides fast vs slow lane (30 s) |
| `jax_version`, `numpy_version`, `jax_default_backend` | string | as in the broad-E5 fixtures |
| `jax_enable_x64` | bool | process default; FD legs record their own per-test context in `ad_vs_fd[].x64_context` |
| `precision` | string | the `Simulation` precision argument |
| `recapture_command` | string | the exact command that regenerates this file from a clean checkout |
| `recapture_entry_point`, `recapture_vessl_yaml` | string | the tracked driver path and the tracked VESSL YAML the measurement ran under (bare paths, `git ls-files`-resolvable) |
| `wall_time_note` | string | what `wall_time_s` sums |
| `run_id_note`, `post_run_edits` | string | schema_version ≥ 3: which provenance strings were written after the pod's assemble step and from what (the run id from the backed-up log filename when `VESSL_RUN_ID` was unset; `supersedes` / `supersedes_reason` when the pod ran with the previous run's constants). Numbers are never on this list |

## `fixture`

The builder constants, copied at write time so the JSON is self-describing:
`a_m`, `b_m`, `dx_ladder_m`, `n_ladder`, `domain_x_m`, `port_planes_m` (left, right),
`reference_planes_default_m`, `reference_planes_shifted_m`, `probe_planes_m`,
`pec_short_x_m`, `slab_x_m`, `slab_eps_r`, `pec_short_window_x_m`, `freqs_hz`, `f0_hz`,
`bandwidth`, `band_centre_bin`, `num_periods`, `lanes`, `boundary` (`"cpml-x, pec-y, pec-z"`).
The replay gate asserts these equal the builder's live constants; a drift means the fixture
was measured on a different geometry than the one now declared.

## `cells[]` — one per (dut, dx, lane)

| key | type | meaning |
|---|---|---|
| `dut` | string | `"thru"`, `"pec_short"`, `"slab"` |
| `dx_m` | number | rung |
| `lane` | string | `"false"` or `"flux"` (`normalize` argument as a string) |
| `rung` | string | `"coarse"`, `"mid"`, `"fine"` |
| `cpml_layers` | int | derived count (17 / 34 / 68) |
| `fc_te10_numerical_hz` | number | from `numerical_te10_cutoff_hz` on this cell's grid (preflight's wall-to-wall reader) |
| `port_f_cutoff_hz` | [number, number] | `WaveguidePortConfig.f_cutoff` of the two ports — the cutoff the extractor's β / Z_TE actually use (`port_cutoff_hz` in the builder) |
| `fc_discrete_guide_hz` | number | TE10 cutoff of the Yee-discretized 9/18/36-cell guide, `kc = (2/dx)·sin(π·dx/2a)` |
| `num_periods` | number | 40 |
| `n_steps` | int | realised from `num_periods` |
| `dt_s` | number | grid time step |
| `grid_shape` | [int, int, int] | padded grid |
| `guide_cells_yz` | [int, int] | 9/18/36 and 4/8/16 |
| `dut_cells` | int or null | rasterized DUT cell count (null for thru) |
| `dut_runs_xyz` | [int, int, int] or null | per-axis run lengths |
| `preflight` | array of {`code`, `severity`, `message`} | every finding, verbatim, in emission order; empty list when clean |
| `settling_db` | object | `{port_name: value_db}` per driven port — the ring-down witness, mandatory |
| `settling_records` | array | per extractor call, per port and record (`v_probe_t`, `v_ref_t`, `i_probe_t`, `i_ref_t`): `peak`, `end` (mean of the last 10 %), `db`, `n_nonzero`, `peak_is_zero` — the numbers the witness is built from, so a degenerate record (peak exactly 0 → the witness reads 0 dB) is visible |
| `settling_rerun` | object or null | present when a drive exceeded −40 dB: `{num_periods, n_steps, settling_db, settling_records, s_params, max_abs_s_shift_vs_40_periods, ...metrics}` of the doubled-record rerun |
| `warnings` | array of {`message`, `count`} | every Python warning emitted by the solve, verbatim, deduplicated with a count |
| `s_params` | object | `{"S11": [[re, im], ...], "S21": ..., "S12": ..., "S22": ...}` per frequency bin, at the default reference planes |
| `reference_planes_m` | [number, number] | as reported by `WaveguideSMatrixResult.reference_planes` |
| `column_power_max` | number | `max_f Σ_i |S_ij|²` |
| `reciprocity_mag_mean` | number | `mean_f |S21|-|S12| / max` |
| `reciprocity_complex_max` | number | `max_f |S21 − S12| / max|S|` |
| `power_closure_max` | number | `max_f |1 − Σ_i |S_ij|²|` (slab only meaningful) |
| `non_vacuity_max_s11` | number | `max_f |S11|`; must exceed 0.20 on both reflecting DUTs |

## `ladder`

Keyed `"<observable>|<lane>"` with observable ∈ (`slab_s11_mag`, `slab_s21_mag`,
`slab_s21_phase_deg`, `pec_short_s11_mag`, `pec_short_s11_phase_deg`). Each holds:
`values_by_rung` (per bin, per rung), `coarse_delta_per_bin`, `fine_delta_per_bin`,
`coarse_delta_worst`, `fine_delta_worst`, `excess_worst` (= max over bins of
fine_delta − coarse_delta; the gate is `excess ≤ floor` on EVERY bin), `worst_bin_hz`, `floor`
(0.005 or 1.0), `gate_pass` (bool), `monotone_fraction_of_bins`, `successive_ratio_per_bin`
(null where the coarse delta is inside the floor — the ratio is not conditioned there),
`successive_ratio_worst` (the conditioned ratio farthest, in log space, from the window's centre),
`successive_ratio_worst_bin_hz`, `n_conditioned_bins`, `ratio_window`, `interpretable` (bool: every
conditioned ratio inside [0.15, 0.70]; vacuously true with no conditioned bin), `richardson` = per
adjacent pair `{pair: [dx_a, dx_b], estimate_per_bin, oracle_per_bin, abs_diff_per_bin,
max_abs_diff, max_abs_diff_bin_hz, finer_rung_abs_diff_max, oracle_continuous_per_bin,
max_abs_diff_continuous (PEC-short phase only)}` (absent for `pec_short_s11_mag`),
`richardson_max_abs_diff`, `pinned_richardson_gate` / `pinned_monotone_fraction_min` (null on the
first run, filled by the pin commit), and `verdict` ∈ `{"pass", "fail", "not_interpretable"}`. If a
fourth rung a/72 was added, it appears in `values_by_rung` and `fixture.dx_ladder_m` records it.

## `plane_shift`

Keyed `"<dut>|<lane>"` (the legs rung): `dx_m`, `rung`, `reference_planes_base_m`,
`reference_planes_shifted_m` (as reported by the result), `shift_m`, `s_params_shifted`,
`settling_db_shifted`, `abs_s_max_diff` and `abs_s_allclose` (whole matrix, base vs shifted),
`fc_port_hz` / `fc_predeclared_hz`,
`rotation_deg` = `{S11: {predicted_yee, predicted_continuous, predicted_port_beta, measured,
resid_yee_max, resid_cont_max, resid_port_beta_max, wrong_sign_resid_min}, S22: ..., S21: ...,
S12: ...}` per bin (`predicted_port_beta` uses the extractor's own `f_cutoff`; `resid_port_beta_max`
is the mechanism witness that the shift is a pure `exp(∓jβ_port·s)`), the matrix-wide
`resid_yee_max`, `resid_cont_max`, `resid_port_beta_max`, `wrong_sign_resid_min`, and
`gradient_invariance` keyed `"<theta_kind>:<objective>"` (`s21_complex` / `s11_complex` combine the
re/im objectives) = `{kind: "magnitude"|"complex", value_base, value_shifted, rotated_base
(complex only), phi_measured_deg, phi_predeclared_deg, rel_change, rel_change_predeclared_phi,
report_bar: 0.01, pinned_gate: null|number}` or `{skipped_under_ulp_floor: true, reason}` when the
base FD leg could not resolve the gradient. `rel_change` (the tested quantity) rotates by the
measured `∠(S_shift/S_base)` at the band-centre bin — the unit-modulus factor the extractor
applied — so it isolates the gradient property from the value of β; `rel_change_predeclared_phi`
uses `2β_yee(c/2a)Δ`. `pinned_gate` stays null on the first run and is filled by the same PR from
`gate_from_envelope(measured, quantum=1000)`.

schema_version ≥ 3: each entry carries `base_precision` / `shift_precision` (both `"float32"`:
criterion 3(b) is NOT under the x64 declaration, so both sides of `rel_change` are float32 as in
run 2). The closing run's plane-shift stage read its base gradient from `g_ad`, which the
declaration had made the x64 primary on the flux lane, against a float32 shifted gradient; the pin
step (`rebase_gradient_invariance_float32`) rebuilt those six entries from the stored float32
numbers and kept the mixed reading under `gradient_invariance_x64_base` keyed the same way, where
`rel_change` reports the float32 gradient's distance from x64 on that lane (5.9e-7 … 4.7e-6 on the
in-program legs; 96.3 on the zero-derivative leg) and is not a plane-invariance number.

`plane_shift.cheap_refute` records the §8 refute (plane-shift stage under a local copy of
`_shift_modal_waves` with the shift sign flipped): `resid_yee_min_over_entries`,
`resid_yee_max_over_entries`, `rotation_gate_would_pass` (must be false), `abs_s_still_invariant`,
`per_case`, `rung`.

## `ad_vs_fd[]`

`dut`, `lane`, `dx_m`, `rung`, `objective` (`s11_mag2`, `s21_mag2`, `re_s21`, `im_s21`,
`re_s11`, `im_s11`), `theta_kind` (`"eps"` or `"sigma"`), `theta0`, `h`, `x64_context` (bool),
`loss_dtype`, `s_dtype_fd`, `checkpoint_segments`, `value_at_theta0`, `grad_dtype`,
`expected_ulp_floor_skip` (bool), `f_plus`, `f_minus`, `fd_ulp_span`, `ulp_floor` (1e4), `g_ad`,
`g_fd`, `rel`, `gate` (0.05), `verdict` ∈ `{"pass", "fail", "skipped_under_ulp_floor", "report_only"}`,
`forward_identity` = `{max_abs_diff, max_scaled_diff, worst_entry, abs_s_at_worst, rtol, atol,
pass}` (the θ0 reverse-mode-traced primal vs the untraced call; `max_scaled_diff ≤ 1` is the
rtol 1e-5 / atol 1e-7 gate), `forward_identity_concrete_override_vs_plain` (eps legs: the concrete
no-op override vs the plain call, the form of `tests/unit/autodiff/test_waveguide_flux_ad.py:104`), and
`x64_witness` (report-only, first objective of each (dut, lane, kind) and every non-finite float32
gradient): `{g_ad_x64, value_x64, forward_identity_x64}` from the same reverse-mode call under a
scoped x64 context.

schema_version ≥ 3 adds, per leg: `primary_precision` ∈ `{"float32", "x64"}` — which reading
`g_ad`, `rel`, `verdict` and `forward_identity` hold (x64 on a lane in `X64_DECLARED_LANES` when
the leg carries an `x64_witness`, which from run 3 on is every leg of such a lane);
`ad_vs_fd_float32` = the float32 `{g_ad, g_fd, rel, fd_ulp_span, verdict, ...}` entry and
`forward_identity_float32` = the float32 identity metric, always stored so the pre-declaration's
section-4 falsifier (float32 primary must reproduce run 2's 9 red) replays from the file at zero
cost; `zero_derivative` = `{ratio, same_sign, ratio_max: 3, verdict}` on the pre-declared
zero-derivative leg (`EXPECTED_ULP_SKIP`) whose FD resolved above the ULP floor — a REPORT beside
a `verdict == "report_only"` leg, never read as the verdict (closing note §2; the ratio on run 3 is
5.709, outside the factor-3 band, written so report_only is not mistaken for pass);
`report_only_reason` says why.

Schema 4 uses `stencil="forward2"` for eps with `f0`, `f_plus` (f_h), `f_2h`,
`fd_ulp_budget`, and `fd_validity` certificates for every full-array stencil arm;
`g_fd = (-3*f0 + 4*f_plus - f_2h)/(2*h)`. Sigma retains `central2` and `f_minus`.
Missing/invalid mandatory records block replay. The four PEC-short eps legs are
Re/Im S11 on both lanes; the lossless PEC eps magnitude family, including its
plane-shift gradient family, is removed by the amendment. The 0.05 relative gate
and 1e4 ULP floor are unchanged. Schema 1–3 keep their historical interpretation.

## `port_cutoff`

`length_between_declared_planes_m` (0.08128) and `per_rung["<rung>|<lane>"]` =
`{fc_fit_hz, rms_deg_at_fit, const_deg_at_fit, fc_c_over_2a_hz, rms_deg_at_c_over_2a,
fc_discrete_guide_hz, rms_deg_at_discrete_guide, fc_port_hz, rms_deg_at_port_cutoff,
port_cutoff_effective_width_cells}` — the guide's TE10 cutoff fitted from the thru's S21 phase
(`unwrap(∠S21) = −β_yee(f; fc)·L + const`) against the cutoff the port config carries. Report-only.

## `referee`

`pec_short`: per rung and lane `{min_s11, max_s11, mean_s11, bins_above_1_03: [...]}` against
0.99 / 1.03 / 0.02. `slab_airy`: per rung and lane `{max_mag_abs_diff, max_phase_diff_deg,
worst_bin_hz, oracle_shift_convention: "exp(-2j beta_v d_L) / exp(-1j beta_v (d_L+d_R))",
d_left_m, d_right_m}` against 0.05 / 15°. `broad_e5_replay`: the five fixture paths and their
gate test, listed for the 3(d) set, not re-run here.

## `physics_gates`

Fine-rung values with their gates: `column_power` (1.02), `reciprocity_mag` (0.01),
`reciprocity_complex` (0.01, first measurement report-only if above), `power_closure`
(report-only here; gated in WP3), `settling_all_below_minus_40_db` (bool).

## Closure witness — `closure_witness.json`

Written by the waveguide chain battery closure measure investigation, replayed by
`tests/oracle/test_waveguide_chain_battery_closure.py`. It answers the one thing `fixture.json`
cannot answer about itself: `physics_gates[*].power_closure_gate` reads
`"report-only (WP3)"` because the flux lane's `1 − Σ|S|²` is built from Poynting integrals
taken at the two PORT PROBE planes, so port column power and the S-matrix are ONE witness.
This file records the same power balance measured at two planes the extractor never samples.

**Routes.** A (port): `1 − |S11|² − |S21|²` from
`compute_waveguide_s_matrix(normalize="flux", num_periods=40)`, column 0. B (interior): two
full-plane `add_flux_monitor` planes at `x = 0.04572 m` (`guide_in`, 18 coarse cells) and
`x = 0.07620 m` (`guide_out`, 30 coarse cells) — 4 coarse cells outside the nearer slab face,
strictly between the port probe planes (0.03810 / 0.08382 m) and the slab — read on two
single-port solves, the `slab` device run and a `thru` reference run:
`closure_M = [F_dev(guide_in) − F_dev(guide_out)] / F_ref(guide_in)`.
Gate: `max_f |closure_S − closure_M| ≤ 0.02`, the column-power tolerance named by the plan's
WP3 Falsifier. Independence scope: the PLANE INDEX only. Both routes integrate the same
transverse window with the same uniform `dA = dx²` (measured `u[0,10)`, `v[0,5)`,
`dA = 6.4516003e-06`) through `rfx/probes/probes.py::flux_spectrum` — the port's `aperture_dA`,
which drops the +face PEC cell, serves the modal V/I integral and reaches neither monitor. So a
shared-kernel defect that scales every plane equally, and any area-weighting error, cancel in
both ratios and are not caught. The reference-plane de-embedding is not caught either: both
routes are magnitude-only, `|S| = sqrt(P_num / P_inc)` is built from flux alone and `ref_shifts`
reaches only `jnp.angle(ratio)`. Measured with a positive control that the shift really acted:
moving the left reference plane five coarse cells (0.02032 → 0.03302 m) swings `∠S11` by 277.3°
while `closure_S` moves 1.09e-07 and `|S|` moves 7.0e-08, against a 0.02 gate — so the one-cell
port aperture cutoff error (issue #868) cannot reach this witness. What IS caught: any failure of power transport in the
guide between the two plane pairs. A wrong plane index is caught only when it mis-snaps into the
slab or the absorber, because the closure residual is plane-invariant in a lossless source-free
region — the port planes (k = 15/33) give `max|closure_S| = 9.033e-05` and the interior planes
(k = 18/30) give `max|closure_M| = 6.887e-05`, agreeing to 2.146e-05 across a three-cell move.

**Rung and cost.** Coarse rung only: `dx = 2.54 mm`, 17 CPML layers, grid 83 × 10 × 5,
713 steps at `num_periods = 40`, `precision="float32"`, jax 0.6.2 on CPU. Wall time
9.80 s (flux lane) + 1.16 s (device) + 1.20 s (reference) = 13.5 s total, so the live
re-measurement stays in the fast lane (contract criterion 3, "fast lane when ≤ 30 s").

**Measured** (`closure_witness.json` keys in brackets):

| quantity | band centre, 10.00 GHz | worst bin, 8.60 GHz |
|---|---|---|
| route A, port planes [`closure_s_per_bin`] | 7.067e-06 | 9.033e-05 |
| route B, interior planes [`closure_m_per_bin`] | 3.839e-06 | 6.887e-05 |
| \|A − B\| [`abs_diff_per_bin`] | 3.228e-06 | **2.146e-05** [`max_abs_diff`] |

Verdict `pass` [`verdict`]: 2.146e-05 against the 0.02 gate. Read honestly — both routes put
the closure residual at ~1e-05, the float32 field-noise floor of this rung, so the measurement
BOUNDS the disagreement rather than resolving a physical closure defect. Three checks say the
bound is real rather than an artefact of two identical computations:

- the interior planes reproduce the magnitudes separately, not only their sum:
  `1 − F_dev(in)/F_ref(in)` vs `|S11|²` differs by at most 2.674e-05, `F_dev(out)/F_ref(in)`
  vs `|S21|²` by at most 2.250e-05;
- the empty guide transports power between the two monitor planes to
  `max_f |F_ref(out)/F_ref(in) − 1| = 7.147e-06`, so neither plane is mis-snapped;
- re-summing the SAME complex64 accumulators in float64 (`flux_exact_f64`, the sanctioned
  remedy for the issue-#304 subnormal flush) moves `closure_M` by at most 3.080e-07, so the
  2.146e-05 route difference is field-level float32 noise, not host-side cancellation. The
  interior fluxes are ~1e-24 W, far above the float32 minimum normal, and no bin reads zero.

A 5 % scaling of `F_dev(guide_out)` drives the gate red (`test_a_perturbed_interior_flux_makes_the_gate_red`),
which is what says the gate measures the balance rather than passing on agreement of noise.

**Settling witness** [`flux_lane.settling_db`, `device_run.settling_db`,
`reference_run.settling_db`], all at `num_periods = 40`, all below the −40 dB line:
flux lane left −81.35 dB / right −79.54 dB; device monitor run −86.65 dB; reference monitor
run −98.72 dB.

**Preflight** [`flux_lane.preflight`, `device_run.preflight`, `reference_run.preflight`],
verbatim and part of the result. Both slab solves emit the same four advisories as
`fixture.json`'s `("slab", "coarse")` cell:

> dielectric 'diel' on x: 5.1 cells per λ_eff (eps_r=4.00, freq_max=11.6GHz, dx=2.54mm). Need ≥20 cells/λ_eff for phase-accurate propagation. S-parameter extraction amplifies ε-interface phase error into |S| magnitude error; ~5% |S21| deficit expected at 17 cells/λ_eff.

> dielectric 'diel' on y: 5.1 cells per λ_eff (eps_r=4.00, freq_max=11.6GHz, dx=2.54mm). Need ≥20 cells/λ_eff for phase-accurate propagation. S-parameter extraction amplifies ε-interface phase error into |S| magnitude error; ~5% |S21| deficit expected at 17 cells/λ_eff.

> dielectric 'diel' on z: 5.1 cells per λ_eff (eps_r=4.00, freq_max=11.6GHz, dx=2.54mm). Need ≥20 cells/λ_eff for phase-accurate propagation. S-parameter extraction amplifies ε-interface phase error into |S| magnitude error; ~5% |S21| deficit expected at 17 cells/λ_eff.

> all dielectric(s) ['diel'] are perfectly lossless in an open (CPML) domain. If you are measuring Q / resonance, this gives an ARTIFICIALLY infinite Q (design-guide Anti-Pattern #1, an R5 surface-metric trap) — add loss, e.g. sigma = 2*pi*f*eps0*eps_r*tan_delta. (Harmless if you are not measuring Q.)

The `thru` reference run is preflight-clean, matching `fixture.json`'s `("thru", "coarse")`
cell. Every Python warning of every solve is stored verbatim and deduplicated under each
run's `warnings` key.

**What this witness does NOT bound.** Both routes divide by a reference run's net flux, so a
reflection at the far absorber biases `F_ref` and the flux lane's `F_ref[i]` by the same
factor and cancels in the comparison. A travelling backward wave carries the same power at
every plane, so the `F_ref(out)/F_ref(in) = 1` check above cannot see it either. The absorber
is bounded by the battery's own thru gates, not here. Likewise, a defect in `flux_spectrum`
that scales every plane equally is invisible to this test by construction.

**Report-only, from committed artifacts and no extra solve.** The same interior fluxes place
the `normalize=False` (modal V/I) lane's non-passivity where it belongs. At the coarse rung
`fixture.json`'s `slab|coarse|false` cell has column-0 closure residual 1.759e-02, while the
interior monitors put the physical power imbalance at 6.887e-05 —
`max_f |closure_S(false) − closure_M| = 1.756e-02`, 800x the flux lane's disagreement and
still inside 0.02. The `thru|coarse|false` cell shows 1.825e-02 on an EMPTY guide, where no
DUT can absorb anything, which corroborates the reading: the V/I lane's ~1.8 % is extractor
error, not lost power. (Dated reading, superseded on two counts. These are run 1's numbers, on
the N+1-cell port of #868; the gated artifact `fixture_v18_close.json` reads 7.114e-03 for the
slab cell and 6.135e-03 on the empty guide. And the mechanism has since been measured, on that
artifact: cell-centred port templates against node-registered `Ez`/`Hy`, a TE20 near field at
the driven port read back as TE10 — issue #873,
closed 2026-09-21 as a stated accuracy.) The mechanism this paragraph originally named — a Yee
`Z_TE` magnitude error — was INFERRED here, not instrumented. What supports it: the extractor's own docstring records ~3 % `Z_TE` error on
`normalize=False` S11 at `dx/λ = 0.07`, and the excess falls as `dx²` across the battery's rungs
(1.8253e-02, 4.0817e-03, 9.8341e-04 at dx = 2.54, 1.27, 0.635 mm; ratios 4.47 and 4.15). The
missing step is a direct comparison of the lane's modal `Z_TE` against the analytic value at the
coarse rung (that step was overtaken by the near-field composition measurement; #873 is closed).
Not gated — it was not pre-declared, and the plan's WP3
comparison is against the flux lane.

**Provenance.** `provenance.run_lane` reads `"local"` — this measurement ran on a CPU
developer box, not on VESSL. Unlike `fixture.json`, that does not make it
non-claims-bearing: the whole measurement is 13.5 s, so
`test_live_closure_routes_agree_within_the_column_power_tolerance` re-runs it on every
fast-lane invocation and re-asserts the gate against physics. The artifact is a replay
convenience and a record of the intermediates, not the only evidence.

**Schema.** `schema` / `schema_version`, `declaration` (gate, gate source, both route
formulas, monitor positions in metres and in coarse cells, the independence scope sentence,
`settling_db_max`, `non_vacuity_min_s11`), `rung` / `dx_m` / `dut` / `reference_dut` /
`num_periods` / `band_centre_bin` / `freqs_hz`, `flux_lane` (`preflight`, `warnings`,
`settling_db`, `reference_planes_m`, `s_params` in the `fixture.json` `[re, im]` form,
`wall_time_s`), `device_run` and `reference_run` (`dut`, `dx_m`, `n_steps`, `grid_shape`,
`cpml_layers`, `preflight`, `warnings`, `settling_db`, `flux`, `flux_exact_f64`,
`wall_time_s`), the per-bin dumps `s11_mag2_per_bin` / `s21_mag2_per_bin` /
`closure_s_per_bin` / `closure_m_per_bin` / `abs_diff_per_bin`, the headline
`max_abs_diff` / `worst_bin_index` / `worst_bin_hz` / `closure_*_at_worst` /
`closure_*_at_centre` / `abs_diff_at_centre` / `non_vacuity_max_s11`, `verdict`,
`wall_time_s`, `generated_at`, `provenance` and `driver`. The replay test recomputes both
routes from the raw per-bin intermediates and compares with the stored headline, so a
hand-edited summary cannot pass.
