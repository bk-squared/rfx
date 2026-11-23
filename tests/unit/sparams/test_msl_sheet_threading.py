"""#679 — surface-impedance (f0) sheet threading through the MSL S-parameter lane.

``compute_msl_s_matrix`` used to refuse ``surface_impedance_f0`` thin
conductors (the "MSL S-parameter" fence, #677 G9). Every FDTD dispatch of
the lane goes through the public ``run()``/``forward()``, which already
assemble their own materials with ``sheet_specs`` and build the
sheet-impedance ctx against their own final pec_mask — so the fence removal
alone makes the lane sheet-capable, with NO lane-level ctx plumbing. These
tests pin that with pre-declared oracles (issue #679; the
completing-is-not-the-property lesson of
``test_vmap_sweep_fallback_still_applies_the_sheet``):

O1  (removed 2026-09-21, #1022) no-sheet identity against a byte-exact golden.
    It answered a one-time question -- did removing the fence change the
    no-sheet result. Every deliberate change to the MSL lane since made the
    golden stale by design: max |S - golden| was 2.660e-07 at the capture commit
    a96c23f7 (the platform floor off VESSL), 5.331e-05 after f990f9a0 (PR #981,
    MSL source interval) and 3.726e-03 after 65edc345 (PR #986, current
    interpolated onto the voltage reference plane), as bisected on #1022.
    WHAT IS NO LONGER PINNED: the absolute S of the UNIFORM-grid MSL lane on this
    board; no committed test compares it with a stored reference any more. What
    remains is a different thing: ``test_msl_sparam_ad.py`` holds the
    NON-UNIFORM coupon to ``msl_s_matrix_golden.npy`` within rtol 5e-3 / atol
    2e-3, also on the weekly lane. The no-sheet run itself still executes here
    as the baseline of O2 and O3.
O2  Rs->0 limit — a tiny-Rs0 f0 sheet reproduces the PEC-sheet realization
    of the same mask (the #677 footprint-identity tooth, through the full
    MSL extraction).
O3  loss monotonic on the low-Rs branch; the f0-vs-PEC dispersion static
    (the sheet realization changes LOSS, never the structure).

Plus the dispatch smokes the scout's plan asked for: fast threading witness
(uniform run()), NU (``dz_profile`` -> run_nonuniform_path) and AD
(``eps_override`` -> forward()).

Fixture: the calibrated dx=80um RO4350B laplace thru of
``test_msl_port_integration.py``, shortened to L_LINE=8mm. The sheet is
z-normal, floating in the air 2 cells above the 1-cell trace, x in
[4.5, 7.5] mm — clear of both feed planes (x=2/10 mm).

It is NOT clear of the N-probe spans, and an earlier version of this
docstring said it was. ``add_msl_port`` ignores the ``_MSLPortEntry``
offset/spacing defaults (5/3) whenever the caller omits them and
auto-resolves instead (``rfx/api/__init__.py``:1813-1837), giving
offset=31, spacing=12 here — measured during a real
``compute_msl_s_matrix`` call on this fixture:

    +x probes  x = [4.48, 5.44, 6.40, 7.36, 8.32] mm
    -x probes  x = [7.52, 6.56, 5.60, 4.64, 3.68] mm
    sheet      x = [4.56, 7.44] mm  (cells 65..101)

Three of five probes per port sit ON the sheet. The result survives
because production ``S`` reads **probe 0 only** (the V-I split at the
reference plane), and probe 0 clears the sheet by exactly ONE cell
(80um) at each port: p1 probe 0 at cell 64 vs first sheet cell 65, p2
probe 0 at cell 102 vs last sheet cell 101. The retained N-probe fit
diagnostics (``Z0``, ``beta``, ``q``) ARE biased by the sheet inside
their span; they are not asserted on here, and they never enter ``S``
(``rfx/api/_sparams.py``: the wave split uses the analytic
Hammerstad-Jensen ``z0_hj_per_port``).

That one-cell margin is the whole protection, so
``test_probe0_clears_the_sheet`` below asserts it from the resolved
coordinates. Widening ``SHEET_X`` by one cell at each end would put
probe 0 on a lossy plane and silently invalidate every oracle in this
module.

Preflight context (R5 / preflight-quoting rule) — every settled run below
emits the same 7 ADVISORY preflight findings, re-printed verbatim by
``_settled``: 1-cell PEC trace advisory, pec_faces-with-finite-PEC
advisory, lossless-dielectric advisory, and the per-port
3-substrate-cell + mixed-cell-danger-zone advisories (h_sub/dx = 3.175).
They describe known Z0-bias envelopes of this deliberately coarse CPU
fixture, not defects; the oracles below compare runs of the SAME fixture
against each other (identity, limit, monotonicity), which is insensitive
to the shared discretization bias. The settled sheet-free extraction also
warns: standing-wave nulls at 4.4-5.0 GHz (3 bins, ``reliable`` False
there — outside the 3.0-4.5 GHz gate band used below), a ~20% Z0
honesty-guard deviation vs Hammerstad-Jensen (the documented coarse-mesh
staircase envelope), and the passivity projection clipping a worst
sigma_max of 1.001 (extraction ripple; the LOSSY sheet runs rs1/rs5/rs25
measured raw-passive, no projection warning).

Heavy tests are ``@pytest.mark.slow`` (weekly lane); the fast lane keeps
the threading witness and the NU smoke.
The drift-lock values are midpoints of Mac and x86 CPU readings with 16 CPML layers and reference planes 116 cells from the feed.
"""

import sys
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.simulation import _suggest_checkpoint_segments
from tests._msl_probe0 import line_s


RO4350B_RELATIVE_PERMITTIVITY = 3.66
EPS_R = RO4350B_RELATIVE_PERMITTIVITY
SUBSTRATE_THICKNESS_M = 254e-6
H_SUB = SUBSTRATE_THICKNESS_M
TRACE_WIDTH_M = 600e-6
W_TRACE = TRACE_WIDTH_M
THRU_LINE_LENGTH_M = 8e-3
L_LINE = THRU_LINE_LENGTH_M
FEED_TO_DOMAIN_EDGE_M = 2e-3
PORT_MARGIN = FEED_TO_DOMAIN_EDGE_M
DX = H_SUB / 3
F_MAX = 5e9
LX = L_LINE + 2 * PORT_MARGIN
LY = W_TRACE + 2 * (2 * H_SUB + 8 * DX)
LZ = H_SUB + 1.5e-3
SHEET_RESISTANCE_REFERENCE_HZ = 3.5e9
SHEET_F0 = SHEET_RESISTANCE_REFERENCE_HZ
SHEET_Z = H_SUB + 3.5 * DX
SHEET_X = (4.5e-3, 7.5e-3)
SHEET_HALF_W = 0.7e-3

FREQS = np.linspace(0.5e9, 5e9, 16)
GATE = (FREQS >= 3.0e9) & (FREQS <= 4.5e9)

MU_0 = 4e-7 * np.pi


GATE_O2 = 1e-4


def _sigma_bulk_for_rs0(rs0, f0=SHEET_F0):
    """Invert Rs0 = sqrt(pi*f0*mu0/sigma_bulk)."""
    return float(np.pi * f0 * MU_0 / rs0 ** 2)


def build_msl_thru(sheet=None, dz_profile=None, *, cpml_layers=8, feed_face_cells=None):
    """Two-port MSL thru.  ``sheet``: None | ("f0", sigma_bulk) | ("pec",).

    ``dz_profile`` switches the z axis to the non-uniform lane (the domain
    z extent is then ``sum(dz_profile)``).
    ``cpml_layers`` sets the absorber thickness. ``feed_face_cells`` moves
    both feeds outward from the default 29-cell reference-plane distance,
    preserving the sheet and reference-plane separation, with two-cell probe
    spacing. None retains the automatically resolved probes and original board.
    Declared snapping accepts the trace y +8.656% and PEC witness x/y −2.069%/−5.052% offsets for sheet threading.
    """
    delta = 0.0 if feed_face_cells is None else (feed_face_cells - 29) * DX
    line_length = L_LINE + 2 * delta
    lx = line_length + 2 * PORT_MARGIN
    probe_kwargs = {} if feed_face_cells is None else {
        "n_probe_offset": feed_face_cells, "n_probe_spacing": 2}
    if dz_profile is None:
        sim = Simulation(snap="declared",
            freq_max=F_MAX, domain=(lx, LY, LZ), dx=DX, cpml_layers=cpml_layers,
            boundary=BoundarySpec(x="cpml", y="cpml",
                                  z=Boundary(lo="pec", hi="cpml")),
        )
    else:
        lz = float(np.sum(dz_profile))
        sim = Simulation(snap="declared",
            freq_max=F_MAX, domain=(lx, LY, lz), dx=DX,
            dz_profile=list(dz_profile), cpml_layers=cpml_layers,
            boundary=BoundarySpec(x="cpml", y="cpml",
                                  z=Boundary(lo="pec", hi="cpml")),
        )
    sim.add_material("ro4350b", eps_r=EPS_R)
    sim.add(Box((0.0, 0.0, 0.0), (lx, LY, H_SUB)), material="ro4350b")
    y_c = LY / 2.0
    sim.add(Box((0.0, y_c - W_TRACE / 2, H_SUB),
                (lx, y_c + W_TRACE / 2, H_SUB)), material="pec")
    assert dz_profile is not None or [(int(spec.normal_axis), int(spec.plane) - sim.realized_geometry().domain[2].padding[0]) for spec in sim.realized_geometry().sheets] == [(2, 3)], "The realized foil sheet must occupy z node 3 on the uniform board"
    if sheet is not None:
        box = Box((SHEET_X[0] + delta, y_c - SHEET_HALF_W, SHEET_Z),
                  (SHEET_X[1] + delta, y_c + SHEET_HALF_W, SHEET_Z))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if sheet[0] == "f0":
                sim.add_thin_conductor(box, sigma_bulk=sheet[1],
                                       surface_impedance_f0=SHEET_F0)
            else:
                sim.add_thin_conductor(box, sigma_bulk=5.8e7)
    for x, d in ((PORT_MARGIN, "+x"), (PORT_MARGIN + line_length, "-x")):
        sim.add_msl_port(position=(x, y_c, 0.0), width=W_TRACE,
                         height=H_SUB, direction=d, impedance=50.0, **probe_kwargs)
    return sim



_CACHE: dict = {}

_SHEETS = {
    "off": None,
    "pec": ("pec",),
    "rs_tiny": ("f0", _sigma_bulk_for_rs0(1e-6)),
    "rs1": ("f0", _sigma_bulk_for_rs0(1.0)),
    "rs5": ("f0", _sigma_bulk_for_rs0(5.0)),
    "rs25": ("f0", _sigma_bulk_for_rs0(25.0)),
}


def _settled(tag, *, cpml_layers=8, feed_face_cells=None):
    """Full-settle run (num_periods=12, the integration fixture's setting),
    memoized per (tag, cpml_layers, feed_face_cells). Captured warnings are re-printed verbatim
    (preflight-quoting rule) and returned for assertions."""
    key = (tag, cpml_layers, feed_face_cells)
    if key not in _CACHE:
        sim = build_msl_thru(sheet=_SHEETS[tag], cpml_layers=cpml_layers,
                             feed_face_cells=feed_face_cells)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sim.compute_msl_s_matrix(freqs=FREQS, num_periods=12.0)
        msgs = [str(w.message) for w in caught]
        print(f"\n[msl-sheet {tag}] captured warnings ({len(msgs)}):")
        for m in msgs:
            print(f"[msl-sheet {tag}]  {m}")
        print(f"[msl-sheet {tag}] settling_db = {np.asarray(result.settling_db)}")
        _CACHE[key] = (result, msgs)
    return _CACHE[key]



def test_threading_witness_sheet_changes_s():
    """Completing is not the property — DIFFERING from sheet-free is.

    Short (n_steps=600) unsettled runs: S must be finite and the Rs0=5
    sheet must move it by a resolvable amount. Measured on the change
    commit: max rel |S| difference 1.89e-2 (gate >= 1e-3, ~19x margin).
    All warnings are quoted verbatim and allowed — the run is deliberately
    unsettled, so the settling witness and the Z0 honesty guard both fire
    (measured: 'ring-down settling witness FAILED', Z0 ~ 8.6 ohm at 394%
    deviation); the witness compares the two equally-unsettled runs, not
    their absolute physics.
    """
    F5 = np.linspace(2e9, 4.5e9, 5)

    def short(sheet):
        sim = build_msl_thru(sheet=sheet)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = sim.compute_msl_s_matrix(freqs=F5, n_steps=600)
        for w in caught:
            print(f"[witness sheet={sheet is not None}] WARN: {w.message}")
        return np.asarray(r.S)

    s_on = short(_SHEETS["rs5"])
    s_off = short(None)
    assert np.all(np.isfinite(s_on)), "sheet-bearing MSL run went non-finite"
    assert np.all(np.isfinite(s_off))
    scale = float(np.abs(s_off).max())
    assert scale > 0.0, "sheet-free control recorded no signal — bad fixture"
    rel = float(np.abs(s_on - s_off).max() / scale)
    print(f"[witness] max rel |S_on - S_off| = {rel:.4e}")
    assert rel > 1e-3, (
        f"sheet-on and sheet-free MSL runs agree to {rel:.2e} — the lane "
        f"appears to have simulated a sheet-FREE model (#369 class)")



@pytest.mark.slow
def test_o2_rs_to_zero_matches_pec_sheet():
    """An f0 sheet at Rs0 = 1e-6 ohm/sq must reproduce the legacy PEC-sheet
    realization of the SAME Box (sigma_bulk=5.8e7, no f0 -> pec_mask): the
    #677 operator acts on exactly the tangential edge set apply_pec_mask
    would zero, and at sigma_sheet*dt/eps >> 1 the exponential update
    drives those edges to ~0 like PEC does.

    Reuses the passivity test's settled PEC, tiny-Rs and sheet-free runs
    with 16 CPML layers and reference planes 116 cells from the feed.
    The complex-difference bar remains 1e-4; the sheet-free comparison
    checks that the sheet was applied.
    """
    r_pec, _ = _settled("pec", cpml_layers=16, feed_face_cells=116)
    r_tiny, _ = _settled("rs_tiny", cpml_layers=16, feed_face_cells=116)
    s_pec = np.asarray(r_pec.S)
    s_tiny = np.asarray(r_tiny.S)
    assert np.all(np.isfinite(s_pec)) and np.all(np.isfinite(s_tiny))
    dev_cplx = float(np.abs(s_tiny - s_pec).max())
    dev_mag = float(np.abs(np.abs(s_tiny) - np.abs(s_pec)).max())
    print(f"[O2] max|S_f0(Rs=1e-6) - S_pec| = {dev_cplx:.3e} "
          f"(mag {dev_mag:.3e})")
    print("[O2] |S11| pec:", np.abs(s_pec[0, 0]).round(5))
    print("[O2] |S11| f0 :", np.abs(s_tiny[0, 0]).round(5))
    s_off = np.asarray(_settled("off", cpml_layers=16, feed_face_cells=116)[0].S)
    rel_off = float(np.abs(s_tiny - s_off).max() / np.abs(s_off).max())
    print(f"[O2] control: max rel |S_f0 - S_off| = {rel_off:.3e}")
    assert rel_off > 1e-3, "tiny-Rs sheet is indistinguishable from NO sheet"
    assert dev_cplx < GATE_O2, (
        f"Rs0->0 f0 sheet deviates {dev_cplx:.3e} from the PEC-sheet "
        f"realization (gate {GATE_O2:g}) — the operator is not converging "
        f"to the PEC footprint on the MSL lane")



@pytest.mark.slow
def test_o3_loss_monotonic_dispersion_static_passive():
    """Loss ladder Rs0 = 1e-6, 1, 5 ohm/sq: in-band mean |S21| STRICTLY
    decreasing; the f0 realization's dispersion pinned to the PEC
    realization's; every sheet-on S passive.

    The settled runs use 16 CPML layers and reference planes 116 cells from
    the feed because the port's V·I* reading near the feed reads more power
    than the field carries (known_limitations entry tracked by #2270).
    The rs_tiny, rs1 and rs5 mean |S21| readings on this fixture are recorded
    in test_o3_mean_s21_drift_lock; no readings from the original fixture
    describe this board. Rs25 is also checked for passivity, while the
    ladder's sign is checked only over Rs0 = 1e-6, 1 and 5 ohm/sq.
    Absorption is non-monotonic over the full resistance range, so the
    ladder checks a sign rather than a fixed step size.

    Dispersion gate — the fixture builds a 26.732 mm board:
    8 mm + 2 * (116 - 29) * (254 um / 3) + 2 * 2 mm.
    The comparison uses the extracted dispersion of the FIXED footprint pair:
    the beta-implied equivalent frequency shift
    |f * (beta_f0(1e-6) - beta_pec)/beta_pec| must stay under 50 MHz per
    gate bin — the same 'the realization did not move the structure'
    claim the #677 cavity gate makes (its measured envelope was
    0.58/0.63 MHz; 50 MHz is the generous #679 gate). Measured 2026-09-27
    (issue 1292): 2.71 MHz gate-band max on the current tree (6.2e-4 of f); 6.07 MHz
    on the tree before #1213 (cd237692), 2.48 MHz after it (76f68f9f), 3.92 MHz
    before #1012 (c0b83539). The 0.0499 MHz recorded at the change commit is
    reproduced on none of them. The Rs LADDER
    itself is deliberately NOT beta-gated: a lossy near-field sheet loads
    the line reactively as well, and the ladder's extracted-beta spread
    measured 47-91 MHz equivalent between rungs (quoted below per run) —
    that is loading physics plus N-probe fit sensitivity on this coarse
    open line, not a realization artifact.
    """
    ladder = ["rs_tiny", "rs1", "rs5"]
    s21 = {}
    for tag in ladder + ["rs25"]:
        r, msgs = _settled(tag, cpml_layers=16, feed_face_cells=116)
        S = np.asarray(r.S)
        assert np.all(np.isfinite(S)), f"{tag}: non-finite S"
        s21[tag] = float(np.mean(np.abs(S[1, 0, GATE])))
        sv = np.linalg.svd(S.transpose(2, 0, 1), compute_uv=False)
        sv_max = float(sv.max())
        absorbed = float(np.mean(
            1 - np.abs(S[0, 0, GATE]) ** 2 - np.abs(S[1, 0, GATE]) ** 2))
        print(f"[O3 {tag}] mean|S21|(gate) = {s21[tag]:.6f}  "
              f"sigma_max = {sv_max:.6f}  absorbed = {absorbed:.3e}")
        print(f"[O3 {tag}] |S21|(f) = "
              f"{np.abs(S[1, 0]).round(4)}")
        print(f"[O3 {tag}] beta.real(gate) = "
              f"{np.real(np.asarray(r.beta))[GATE].round(2)}")
        assert sv_max <= 1.0 + 1e-3, (
            f"{tag}: returned S non-passive (sigma_max {sv_max:.4f})")
    off_s21 = float(np.mean(np.abs(np.asarray(_settled('off', cpml_layers=16, feed_face_cells=116)[0].S)[1, 0, GATE])))
    print(f"[O3] mean|S21|(gate): off={off_s21:.6f} " +
          " ".join(f"{t}={s21[t]:.6f}" for t in ladder + ["rs25"]))
    beta_f0 = np.real(np.asarray(_settled("rs_tiny", cpml_layers=16, feed_face_cells=116)[0].beta))
    beta_pec = np.real(np.asarray(_settled("pec", cpml_layers=16, feed_face_cells=116)[0].beta))
    df = np.abs(FREQS * (beta_f0 - beta_pec) / beta_pec)
    worst = float(df[GATE].max())
    print(f"[O3] f0-vs-PEC beta-implied shift: gate-band max "
          f"{worst/1e6:.4f} MHz, full-band max {float(df.max())/1e6:.4f} MHz")
    assert worst < 50e6, (
        f"f0 realization's dispersion moved {worst/1e6:.2f} MHz vs the PEC "
        f"realization of the same mask — the sheet operator must change "
        f"loss, not the structure (#677 tooth; measured 2.71 MHz on the 2026-09-27 tree)")


@pytest.mark.slow
def test_o3_loss_ladder_strictly_decreasing():
    """In-band mean |S21| strictly decreases over Rs0 = 1e-6, 1, 5 ohm/sq.

    Reuses the passivity test and drift lock's memoized settled runs with
    16 CPML layers and reference planes 116 cells from the feed. The values
    are held by test_o3_mean_s21_drift_lock. The sign condition has no
    minimum step size; absorption need not be monotonic at larger Rs0.
    """
    ladder = ["rs_tiny", "rs1", "rs5"]
    s21 = {t: float(np.mean(np.abs(np.asarray(_settled(t, cpml_layers=16, feed_face_cells=116)[0].S)[1, 0, GATE]))) for t in ladder}
    for a, b in zip(ladder, ladder[1:]):
        assert s21[a] > s21[b], (
            f"in-band |S21| not decreasing from Rs0[{a}] to Rs0[{b}]: "
            f"{s21[a]:.6f} -> {s21[b]:.6f}")


O3_MEAN_S21 = {"rs_tiny": 0.9993394613265991,
               "rs1": 0.9965584576129913, "rs5": 0.996361643075943}
O3_DRIFT_TOL = 4e-7


@pytest.mark.slow
def test_o3_mean_s21_drift_lock(record_property):
    """The O3 ladder's values, locked. A code change that moves the in-band mean |S21|
    of this board at Rs0 = 1e-6, 1 or 5 ohm/sq by more than O3_DRIFT_TOL turns this red.

    Pins are midpoints of readings on two CPU platforms, Mac arm64 and x86 Linux,
    with 16 CPML layers and reference planes 116 cells from the feed. The Mac and
    x86 readings, respectively, are:
    rs_tiny: 0.9993396997451782 and 0.99933922290802;
    rs1: 0.9965583682060242 and 0.9965585470199585;
    rs5: 0.9963613748550415 and 0.9963619112968445.
    The largest distance from a reading to its midpoint is 2.682209014892578e-7
    for rs5; the tolerance remains 4e-7.

    Tolerance: 4e-7. The measured Mac arm64 / x86 Linux half-spread on
    this fixture is at most 2.68e-7 (rs5), from the two platform readings
    listed above, taken at 49366e8c and checked in REVIEW-4.md, section 4 (Pins).
    The rs1 run's settling check does not pass at 5 GHz; the lock averages
    3.2-4.4 GHz only.

    Every value is recorded as soon as it is read and all are judged afterwards, so one
    run shows the whole ladder on the machine that ran it.
    The in-band mean |S21| is locked at the line’s analytic impedance (47.89 ohm).
    """
    got = {}
    for tag, want in O3_MEAN_S21.items():
        got[tag] = float(np.mean(np.abs(np.asarray(line_s(_settled(tag, cpml_layers=16, feed_face_cells=116)[0]))[1, 0, GATE])))
        record_property(f"o3_mean_s21_{tag}", got[tag])
        print(f"[O3 drift] {tag}: mean|S21|(gate) = {got[tag]!r} (locked {want!r}, "
              f"diff {got[tag] - want:+.3e}, tol {O3_DRIFT_TOL:.1e})", file=sys.stderr)
    moved = {tag: got[tag] - want for tag, want in O3_MEAN_S21.items()
             if abs(got[tag] - want) > O3_DRIFT_TOL}
    assert not moved, (
        f"in-band mean |S21| moved from the locked values by more than {O3_DRIFT_TOL:.1e} "
        f"(the measured run-to-run spread): {moved}; all readings: {got}")



def test_nu_smoke_sheet_applies_on_dz_profile_lane():
    """Same fixture on the graded-mesh lane (uniform dz_profile — the
    dispatch under test does not depend on the grading ratio): sheet-on and
    sheet-off short runs must differ, pinning that run_nonuniform_path
    receives and applies the ctx (nonuniform.py sheet_specs emission +
    per-node dual spacing #671). Measured on the change commit: max rel
    diff 1.89e-2 (gate >= 1e-3); warnings quoted and allowed as in the
    uniform witness (deliberately unsettled run)."""
    F5 = np.linspace(2e9, 4.5e9, 5)
    prof = [DX] * 22

    def short(sheet):
        sim = build_msl_thru(sheet=sheet, dz_profile=prof)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = sim.compute_msl_s_matrix(freqs=F5, n_steps=600)
        for w in caught:
            print(f"[NU sheet={sheet is not None}] WARN: {w.message}")
        return np.asarray(r.S)

    s_on = short(_SHEETS["rs5"])
    s_off = short(None)
    assert np.all(np.isfinite(s_on)), "NU sheet-bearing run went non-finite"
    scale = float(np.abs(s_off).max())
    assert scale > 0.0
    rel = float(np.abs(s_on - s_off).max() / scale)
    print(f"[NU witness] max rel |S_on - S_off| = {rel:.4e}")
    assert rel > 1e-3, (
        f"NU sheet-on/off agree to {rel:.2e} — run_nonuniform_path appears "
        f"to have dropped the sheet ctx")



@pytest.mark.slow
def test_ad_smoke_eps_override_grad_finite_with_sheet():
    """jax.grad through compute_msl_s_matrix(eps_override=...) with an f0
    sheet registered: the traced forward() dispatch must accept the sheet
    (it used to be fenced) and the gradient must be finite and non-zero
    (a severed tape reads exactly 0.0 — issue #515 class). Measured on the
    change commit: grad = -1.912060e-01.

    ``enforce_passivity=False`` explicitly: mode-independent raw reduction
    (PR #468 defect class — do not rely on the is_tracer default branch).
    Keep exactly the three-period DFT record because padding would change the observable.
    """
    sim = build_msl_thru(sheet=_SHEETS["rs5"])
    grid = sim._build_realized_grid()
    num_periods = 3
    n_steps = grid.num_timesteps(num_periods=num_periods)
    checkpoint_segments = _suggest_checkpoint_segments(n_steps)
    eps_base = jnp.ones(grid.shape, dtype=jnp.float32)
    freqs_ad = np.linspace(2e9, 4.5e9, 4)

    def objective(alpha):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sim.compute_msl_s_matrix(
                freqs=freqs_ad, n_steps=n_steps, num_periods=num_periods,
                eps_override=eps_base * alpha,
                checkpoint_segments=checkpoint_segments, enforce_passivity=False)
        return jnp.real(jnp.sum(jnp.abs(r.S) ** 2))

    grad = jax.grad(objective)(jnp.float32(1.0))
    print(f"[AD smoke] grad = {float(grad):.6e}")
    assert bool(jnp.isfinite(grad)), f"gradient not finite: {grad}"
    assert float(grad) != 0.0, (
        "gradient is exactly 0.0 — the eps_override tape may be severed "
        "(#515 class) on the sheet-bearing forward() dispatch")


def test_probe0_clears_the_sheet():
    """The oracles in this module rest on probe 0 never sampling the sheet.

    Production ``S`` is the V-I split at probe 0, so a sheet overlapping
    probe 0 would put the reference plane, the voltage integration and the
    Ampere-loop current on a lossy conductor. Every oracle here would be
    biased and none of them would fail.

    The margin is ONE cell per port, and ``add_msl_port`` AUTO-RESOLVES the
    probe offset and spacing rather than using the ``_MSLPortEntry``
    defaults, so it can vanish from an edit to ``SHEET_X``, to the frequency
    band or to ``DX`` -- none of which look like they touch probing.

    Compared in GRID indices against the RASTERIZED mask, because that is
    what decides whether probe 0 samples a sheet cell. Nominal ``SHEET_X``
    against physical probe coordinates is the wrong comparison: the grid
    carries CPML pads that physical coordinates exclude, and Box
    rasterization is node-based, so the two differ by cells.
    Both the lossy f0 sheet and the PEC trace need collectors because the PEC trace owns no cell.
    """
    from rfx.api._sparams import _resolve_msl_auto_offsets
    from rfx.sources.msl_port import msl_port_from_entry, msl_probe_x_coords_n

    sim = build_msl_thru(sheet=("f0", _sigma_bulk_for_rs0(1.0)))
    grid = sim._build_grid()

    specs: list = []
    pec_sheets: list = []
    sim._assemble_materials(grid, sheet_specs=specs, pec_sheets=pec_sheets)
    assert len(specs) == 1, f"expected one f0 sheet spec, got {len(specs)}"
    assert len(pec_sheets) == 1, (
        f"expected the PEC trace as one sheet, got {len(pec_sheets)}")
    mask = np.asarray(specs[0].mask)
    sheet_ix = np.where(mask.any(axis=(1, 2)))[0]
    assert sheet_ix.size, "sheet rasterized to zero cells"
    ix_lo, ix_hi = int(sheet_ix.min()), int(sheet_ix.max())

    entries = _resolve_msl_auto_offsets(sim, list(sim._msl_ports), grid)
    assert entries, "fixture registered no MSL ports"

    for pe in entries:
        xs = msl_probe_x_coords_n(
            grid, msl_port_from_entry(pe),
            n_probes=int(pe.n_probes),
            n_offset_cells=pe.n_probe_offset,
            n_spacing_cells=pe.n_probe_spacing,
        )
        ix0 = int(grid.position_to_index(
            (float(xs[0]), 0.5 * LY, SHEET_Z))[0])
        assert not (ix_lo <= ix0 <= ix_hi), (
            f"port {pe.name!r}: probe 0 is at grid ix {ix0}, INSIDE the "
            f"rasterized sheet [{ix_lo}, {ix_hi}]. S would be measured on a "
            f"lossy plane and every oracle here would be silently biased."
        )
        gap = min(abs(ix0 - ix_lo), abs(ix0 - ix_hi))
        assert gap >= 1, (
            f"port {pe.name!r}: probe 0 at grid ix {ix0} is only {gap} cells "
            f"from the rasterized sheet [{ix_lo}, {ix_hi}]."
        )
