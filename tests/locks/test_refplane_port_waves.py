"""Validation battery for the opt-in reference-plane port waves (issue #313).

Phase-1 lanes for ``add_port(reference_plane_cells=N)`` — the
REFERENCE-PLANE architecture promoted by the issue #313 Phase-0 verdict
(closed-box flux referee, 2026-07-10):

FAST (no FDTD / tiny FDTD):
  * extraction-math unit tests on synthetic two-wave line phasors
    (two-plane Zc invariant, measured beta, split, phase-only de-embed,
    byte-frozen legacy diagonals);
  * add_port opt-in validation (wire-only, explicit transverse direction);
  * plumbing contract on the canonical thru (two planes per opted port,
    Phase-0-exact plane geometry, accumulator shapes);
  * DEFAULT-PATH invariance: no opt-in => no plane registration;
    forward() refuses the opt-in before stepping (#2454);
  * short-run run(compute_s_params=True) wiring: diagonals bitwise equal
    to the default path (byte-frozen), off-diagonals move (loud).

SLOW (canonical 16 mm thru, 4000 steps, production driver): the plane-path
measurement lane with gates anchored to the Phase-0 closed-box flux
referee. LOUD RE-BASELINE (issue #313 falsifier item 8): the committed
legacy battery |S21| regression-lock band [0.35, 0.85]
(tests/unit/sparams/test_lumped_twoport_vi_validation_battery.py) is EXPECTED to fail
on the plane path — the shipped drive-side deflation kappa(f)=1.49-1.86
disappears and |S21| moves to the flux-implied ~0.96-1.0.  That legacy
band stays committed and green for the DEFAULT path; this module carries
the plane-path gates with their own referee-anchored labels, and asserts
explicitly that the plane path leaves the legacy band (proof the fix
moves the number).

Phase-0 referee numbers used as anchors (measured 2026-07-10, closed
6-face flux boxes; see issue #313 Phase-0 comment):
  |S21|_referee = sqrt(P_abs/P_launch) = 0.98431..1.00660 per bin
  reference-plane arch |S21| residual vs referee: -1.18%..-2.54%
  Zc two-plane (mid-line 13/19 mm planes): 47.85..48.63 ohm, Im/Re<=0.69%
  beta/(w/c): 1.048..1.061 (slow-wave, far above numerical dispersion)

HONESTY LABELS: the plane-path |S21| gates below are frozen from a
measured run of THIS implementation (per-port planes at N=3 / 2N=6 cells
outboard — nearer the ports than the Phase-0 mid-line Zc planes) and are
labelled with their distance to the Phase-0 referee.  They are
regression + referee-consistency gates on the canonical thru, NOT an
external cross-solver validation (the openEMS thru remains the final
gate per the issue #313 falsifier list).

No module-level x64 flip (documented complex64 envelope).
"""

from __future__ import annotations

LOCK_PROVENANCE = {
    "fixture": "none",
    "generator": "hand-derived (issue #313 Phase-0 closed-box flux referee, 2026-07-10; SV gate re-measured at b281a69)",
    "commit": "b37b9ab",
    "date": "2026-07-11",
    "run_id": "unknown",
    "host": "unknown",
    "pinned_until": "2027-01-07",
}

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.sources.sources import GaussianPulse
from rfx.probes.probes import decompose_wire_s_matrix
from rfx.probes.refplane import (
    build_wire_refplane_specs,
    decompose_wire_s_matrix_with_reference_planes,
    refplane_beta,
    refplane_centered_current,
    refplane_split,
    refplane_zc_two_plane,
)

C0 = 299792458.0
SYNTHETIC_SLOW_WAVE_RATIO = 1.055

_DX = 0.5e-3
_DOMAIN = (0.032, 0.020, 0.010)
_H = 1.0e-3
_W = 5.0e-3
_X1, _X2 = 0.008, 0.024
_Y_MID = _DOMAIN[1] / 2
_L = _X2 - _X1
_FREQS = np.linspace(3e9, 7e9, 9)
_N_STEPS = 4000


def _build_thru(reference_plane_cells: int | None = None, *, snap="declared") -> Simulation:
    """The committed battery thru, optionally opted into the plane path.

    The trace x/y sizes are solved +2.059%/+7% off the drawing by the preflight effective-size rule, so the lock keeps the declared geometry on purpose.
    """
    sim = Simulation(snap=snap,
        freq_max=10e9, domain=_DOMAIN, dx=_DX,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        cpml_layers=8,
    )
    sim.add_thin_conductor(
        Box((_X1 - _DX, _Y_MID - _W / 2, _H),
            (_X2 + _DX, _Y_MID + _W / 2, _H)),
        sigma_bulk=5.8e7,
    )
    pulse = GaussianPulse(f0=5e9, bandwidth=0.8)
    kw = {}
    if reference_plane_cells is not None:
        kw["reference_plane_cells"] = reference_plane_cells
    sim.add_port(position=(_X1, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="-x", **kw)
    sim.add_port(position=(_X2, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="+x", excite=False, **kw)
    return sim


def test_the_thru_trace_realizes_the_drawn_foil():
    """Build-time (no solve): the trace is one plane and the drawn width.

    Every number in this module is measured THROUGH this strip, so the
    strip's realization is the first thing that must be right. The
    contract's claim is drawn == realized (#931 §1.3); this reads it back
    off the single owner rather than trusting the declaration.

    Measured on this grid: plane z-node 2 (z = 1.0 mm, exactly the
    declared foil plane at the substrate top), footprint
    x nodes 23..57 and y nodes 23..33, i.e. 10 Ey edges across the strip
    = 5.0 mm, the drawn width. The pre-#931 half-open sampler dropped the
    hi row and realized 4.5 mm.
    """
    _assert_thru_trace_realization(_build_thru())


def _assert_thru_trace_realization(sim):
    """Pin the foil itself, independently of conditional preflight notices.

    Ey edges across the strip are counted by ny.
    """
    from rfx.boundaries.pec import realized_wall_planes
    from rfx.geometry.rasterize_grid import coords_from_uniform_grid
    from tests._realized_geometry import realized

    assert sim._pec_faces == {"z_lo"}, "the declared ground must be the z_lo PEC face"
    rz = realized(sim)
    assert rz.sheet_planes == {2: [2]}, rz.sheet_planes
    assert rz.pec_mask is None or not bool(np.asarray(rz.pec_mask).any()), (
        "a foil owns no cell — the trace must not be in the volume mask")
    assert realized_wall_planes(rz.edge_masks, 2) == [2]

    (sheet,) = rz.sheets
    z_realized = float(coords_from_uniform_grid(rz.grid).z[sheet.plane])
    assert abs(z_realized - _H) < 1e-12, (
        f"trace plane {z_realized} differs from declared height {_H}")
    occ = np.argwhere(np.asarray(sheet.footprint))
    ny = int(occ[:, 1].max() - occ[:, 1].min())
    nx = int(occ[:, 0].max() - occ[:, 0].min())
    assert abs(ny * _DX - _W) < 1e-12, (ny, ny * _DX, _W)
    assert abs(nx * _DX - ((_X2 + _DX) - (_X1 - _DX))) < 1e-12, nx



def _synthetic_line(freqs, zc_true, beta, dt):
    """Helpers for a clean two-wave uniform line in DFT phasor convention.

    Forward (+x) wave ``f0 e^{-j beta x}``, backward ``g0 e^{+j beta x}``;
    V = f + g, I(+x) = (f - g)/Zc.  Raw loop currents are synthesized so
    that ``refplane_centered_current`` (the average of the two loops)
    returns the exact line current. History (S2 M2): the raw currents used to
    be divided by exp(+j w dt/2), because that function applied the half
    step; the DFT kernel stamps H at (n + 1/2) dt now and the function only
    centres in space, so the raw currents are the physically stamped ones.
    ``dt`` is kept in the signature for the callers.
    """
    w = 2 * np.pi * np.asarray(freqs, dtype=np.float64)
    hcorr = np.ones_like(w)

    def field(x, f0, g0):
        f = f0 * np.exp(-1j * beta * x)
        g = g0 * np.exp(+1j * beta * x)
        return f + g, (f - g) / zc_true

    def raw(i_line):
        return i_line / hcorr, i_line / hcorr

    return field, raw


def test_zc_beta_split_deembed_recover_synthetic_line():
    """Two-plane Zc / measured beta / split / de-embed are exact on a
    clean two-wave line (the algebra the scan accumulators feed).

    Outgoing is the forward (+x) wave at the plane; incoming is backward.
    """
    freqs = _FREQS
    w = 2 * np.pi * freqs
    dt = 9.6e-13
    dx = _DX
    zc_true = 48.3
    beta_true = SYNTHETIC_SLOW_WAVE_RATIO * w / C0
    n = 3
    d = n * dx
    field, raw = _synthetic_line(freqs, zc_true, beta_true, dt)

    f0 = (1.0 + 0.3j) * np.ones_like(w, dtype=np.complex128)
    g0 = 0.18 * np.exp(1j * 0.4) * f0

    v1, i1 = field(d, f0, g0)
    v2, i2 = field(2 * d, f0, g0)
    im1, ip1 = raw(i1)
    im2, ip2 = raw(i2)
    i1c = refplane_centered_current(im1, ip1, freqs, dt)
    i2c = refplane_centered_current(im2, ip2, freqs, dt)
    assert np.max(np.abs(i1c - i1)) < 1e-12

    zc = refplane_zc_two_plane(v1, i1c, v2, i2c)
    assert np.max(np.abs(zc - zc_true)) < 1e-9, (
        f"two-plane Zc invariant broke: {zc}")

    out1, in1 = refplane_split(v1, i1c, zc, outboard_sign=+1)
    out2, _ = refplane_split(v2, i2c, zc, outboard_sign=+1)
    assert np.max(np.abs(out1 - f0 * np.exp(-1j * beta_true * d))) < 1e-9
    assert np.max(np.abs(in1 - g0 * np.exp(+1j * beta_true * d))) < 1e-9

    beta = refplane_beta(out1, out2, d)
    assert np.max(np.abs(beta / beta_true - 1)) < 1e-12, (
        f"measured beta wrong: {beta / beta_true}")

    a_port = out1 * np.exp(+1j * beta * d)
    assert np.max(np.abs(a_port - f0)) < 1e-9


def _two_port_synthetic(gamma_load, zc_true=48.3, beta_true=None):
    """Full synthetic 2-port plane dataset (drive 0 + mirrored drive 1).

    I(+x) flips sign under the mirror x -> L - x.
    """
    freqs = _FREQS
    w = 2 * np.pi * freqs
    dt = 9.6e-13
    dx = _DX
    if beta_true is None:
        beta_true = SYNTHETIC_SLOW_WAVE_RATIO * w / C0
    n = 3
    d = n * dx
    L = _L
    field, raw = _synthetic_line(freqs, zc_true, beta_true, dt)

    f0 = (1.0 + 0.3j) * np.ones_like(w, dtype=np.complex128)
    g0 = gamma_load * f0 * np.exp(-2j * beta_true * L)

    n_ports, n_freqs = 2, len(freqs)
    plane_v = np.zeros((n_ports, n_ports, 2, n_freqs), dtype=np.complex128)
    plane_im = np.zeros_like(plane_v)
    plane_ip = np.zeros_like(plane_v)

    def fill(j, p, slot, x, sign):
        v, i = field(x, f0, g0)
        im, ip = raw(sign * i)
        plane_v[j, p, slot] = v
        plane_im[j, p, slot] = im
        plane_ip[j, p, slot] = ip

    fill(0, 0, 0, d, +1)
    fill(0, 0, 1, 2 * d, +1)
    fill(0, 1, 0, L - d, +1)
    fill(0, 1, 1, L - 2 * d, +1)
    fill(1, 1, 0, d, -1)
    fill(1, 1, 1, 2 * d, -1)
    fill(1, 0, 0, L - d, -1)
    fill(1, 0, 1, L - 2 * d, -1)

    rng = np.random.default_rng(20260710)
    v_all = (rng.normal(size=(2, 2, n_freqs))
             + 1j * rng.normal(size=(2, 2, n_freqs)))
    i_all = (rng.normal(size=(2, 2, n_freqs))
             + 1j * rng.normal(size=(2, 2, n_freqs)))
    z0 = np.array([50.0, 50.0])
    counts = np.array([3, 3])
    return dict(
        freqs=freqs, dt=dt, dx=dx, n=n, beta_true=beta_true,
        zc_true=zc_true, L=L,
        plane_v=plane_v, plane_im=plane_im, plane_ip=plane_ip,
        v_all=v_all, i_all=i_all, z0=z0, counts=counts,
    )


def test_decompose_refplane_two_port_synthetic_matched():
    """Full wrapper on a matched synthetic thru: diagonals equal zero;
    S21 = S12 = exp(-j beta L) at complex64
    rounding; measured Zc/beta recovered.

    At the receive plane the port-incoming wave carries power.
    """
    s = _two_port_synthetic(gamma_load=0.0)
    S, diag = decompose_wire_s_matrix_with_reference_planes(
        s["v_all"], s["i_all"], s["z0"], s["counts"],
        plane_v=s["plane_v"], plane_im=s["plane_im"], plane_ip=s["plane_ip"],
        plane_enabled=np.array([True, True]),
        plane_offsets=np.array([s["n"], s["n"]]),
        outboard_signs=np.array([1, -1]),
        freqs=s["freqs"], dt=s["dt"], dx=s["dx"],
        return_line_diagnostics=True,
    )
    assert np.max(np.abs(S[0, 0])) < 1e-6
    assert np.max(np.abs(S[1, 1])) < 1e-6
    for p in (0, 1):
        assert np.max(np.abs(diag["zc"][p] - s["zc_true"])) < 1e-6
        assert np.max(np.abs(diag["beta"][p] / s["beta_true"] - 1)) < 1e-9
    expect = np.exp(-1j * s["beta_true"] * s["L"])
    assert np.max(np.abs(S[1, 0] - expect)) < 1e-6
    assert np.max(np.abs(S[0, 1] - expect)) < 1e-6
    d = s["n"] * s["dx"]
    out00, in00 = diag["plane_waves"][(0, 0, 0)]
    assert np.max(np.abs(in00)) < 1e-12
    assert np.max(np.abs(
        out00 - (1.0 + 0.3j) * np.exp(-1j * s["beta_true"] * d))) < 1e-9
    p_net_0 = (np.abs(out00) ** 2 - np.abs(in00) ** 2) / diag["zc"][0].real
    out10, in10 = diag["plane_waves"][(0, 1, 0)]
    p_net_1 = (np.abs(in10) ** 2 - np.abs(out10) ** 2) / diag["zc"][1].real
    assert np.max(np.abs(p_net_1 / p_net_0 - 1)) < 1e-9


@pytest.mark.parametrize("gamma_load", [0.18 * np.exp(1j * 0.4), 0.0],
                         ids=["reflective", "matched"])
def test_decompose_refplane_one_wave_fast_gate(gamma_load):
    """PREDECLARE Instrument: both drive passes remove the termination echo."""
    s = _two_port_synthetic(gamma_load=gamma_load)
    S, diag = _decompose(s, return_line_diagnostics=True)
    expected = np.zeros_like(S, dtype=np.complex128)
    expected[0, 1] = expected[1, 0] = np.exp(-1j * s["beta_true"] * s["L"])
    error = np.max(np.abs(S - expected))
    print(f"one-wave fast gate gamma_load={gamma_load}: max_abs_error={error:.12g}")
    assert error < 1e-6
    for i, j in ((0, 1), (1, 0)):
        assert np.max(np.abs(diag["gamma_far"][(i, j)] - abs(gamma_load))) < 1e-12


def test_decompose_refplane_two_port_synthetic_reflective():
    """Same wrapper with a reflective load (|Gamma|=0.18, the measured
    Phase-0 port mismatch class): the incoming/outgoing separation must
    still recover the exact thru transfer."""
    s = _two_port_synthetic(gamma_load=0.18 * np.exp(1j * 0.4))
    S = decompose_wire_s_matrix_with_reference_planes(
        s["v_all"], s["i_all"], s["z0"], s["counts"],
        plane_v=s["plane_v"], plane_im=s["plane_im"], plane_ip=s["plane_ip"],
        plane_enabled=np.array([True, True]),
        plane_offsets=np.array([s["n"], s["n"]]),
        outboard_signs=np.array([1, -1]),
        freqs=s["freqs"], dt=s["dt"], dx=s["dx"],
    )
    expect = np.exp(-1j * s["beta_true"] * s["L"])
    assert np.max(np.abs(S[1, 0] - expect)) < 1e-6
    assert np.max(np.abs(S[0, 1] - expect)) < 1e-6


def test_decompose_refplane_requires_both_ports_opted():
    """A pair with only ONE opted port keeps the legacy off-diagonals
    (F1 / partial composition intentionally OUT of this phase)."""
    s = _two_port_synthetic(gamma_load=0.0)
    S_legacy = np.asarray(decompose_wire_s_matrix(
        s["v_all"], s["i_all"], s["z0"], s["counts"]), dtype=np.complex64)
    S = decompose_wire_s_matrix_with_reference_planes(
        s["v_all"], s["i_all"], s["z0"], s["counts"],
        plane_v=s["plane_v"], plane_im=s["plane_im"], plane_ip=s["plane_ip"],
        plane_enabled=np.array([True, False]),
        plane_offsets=np.array([s["n"], 0]),
        outboard_signs=np.array([1, -1]),
        freqs=s["freqs"], dt=s["dt"], dx=s["dx"],
    )
    assert S.tobytes() == S_legacy.tobytes()



def _base_sim():
    return Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                      boundary="cpml", cpml_layers=6)


def test_add_port_refplane_rejects_lumped():
    with pytest.raises(NotImplementedError, match="wire ports"):
        _base_sim().add_port(position=(0.01, 0.01, 0.01), component="ez",
                             impedance=50.0, direction="-x",
                             reference_plane_cells=3)


def test_add_port_refplane_requires_direction():
    with pytest.raises(ValueError, match="explicit direction"):
        _base_sim().add_port(position=(0.01, 0.01, 0.0), component="ez",
                             impedance=50.0, extent=1e-3,
                             reference_plane_cells=3)


def test_add_port_refplane_rejects_direction_along_component():
    with pytest.raises(ValueError, match="transverse"):
        _base_sim().add_port(position=(0.01, 0.01, 0.0), component="ex",
                             impedance=50.0, extent=1e-3, direction="+x",
                             reference_plane_cells=3)


def test_add_port_refplane_rejects_nonpositive_n():
    with pytest.raises(ValueError, match=">= 1"):
        _base_sim().add_port(position=(0.01, 0.01, 0.0), component="ez",
                             impedance=50.0, extent=1e-3, direction="-x",
                             reference_plane_cells=0)


def test_nonuniform_lane_guard_fails_loudly():
    """Reference-plane ports on the NU/subgridded lanes raise instead of
    silently returning legacy off-diagonals."""
    sim = _build_thru(reference_plane_cells=3)
    with pytest.raises(NotImplementedError, match="uniform single-device"):
        sim._reject_refplane_ports_off_uniform_lane("non-uniform mesh", None)
    sim._reject_refplane_ports_off_uniform_lane("non-uniform mesh", False)
    _build_thru()._reject_refplane_ports_off_uniform_lane(
        "non-uniform mesh", None)



def _raw_drive(sim, n_steps=8, drive_idx=0):
    grid = sim._build_grid()
    pec_sheets: list = []
    pec_wires: list = []
    mats, dsp, lsp, pm, _, _, _ = sim._assemble_materials(
        grid, pec_sheets=pec_sheets, pec_wires=pec_wires)
    return sim._forward_from_materials(
        grid, mats, dsp, lsp, n_steps=n_steps, checkpoint=False,
        pec_mask=pm, pec_sheets=tuple(pec_sheets),
        pec_wires=tuple(pec_wires), port_s11_freqs=_FREQS,
        _sparam_drive_idx=drive_idx, _return_raw_port_sparams=True)


def test_refplane_registers_two_planes_per_port_with_phase0_geometry():
    """TWO planes per opted port with the Phase-0-exact geometry.

    Hand-derived indices for the canonical thru (dx=0.5mm, CPML pad 8 on
    x/y, PEC z_lo): port 1 at x=8mm -> i=24; planes at 9.5/11.0mm ->
    27/30; port 2 at 24mm -> i=56; planes at 22.5/21.0mm -> 53/50.  Ampere
    loop legs half a cell outside the trace bbox (y 7.5..12.5mm -> j
    23..33 realized; z 1.0..1.5mm -> k 2): Hz columns at j=22/34 spanning
    k=[2,4), Hy rows at k=1/3 spanning j=[23,35) — the Phase-0 probe
    layout with the hi leg one node out (#931: the trace footprint is
    sampled CLOSED, so the drawn 5.0 mm strip realizes y 23..33 where the
    old half-open rule stopped at 32, and the loop leg half a cell outside
    the bbox follows it).
    """
    raw = _raw_drive(_build_thru(reference_plane_cells=3))
    rp = raw["wire_refplane"]
    assert rp is not None and len(rp) == 4, (
        "expected 2 ports x 2 planes registered")
    by_key = {(s.port_index, s.plane_slot): s for s, _ in rp}
    assert set(by_key) == {(0, 0), (0, 1), (1, 0), (1, 1)}

    PADDED_Y_10MM_INDEX = 28
    expected_plane_index = {(0, 0): 27, (0, 1): 30, (1, 0): 53, (1, 1): 50}
    for key, spec in by_key.items():
        assert spec.plane_index == expected_plane_index[key], (
            f"plane index drifted for {key}: {spec.plane_index}")
        assert spec.line_axis == 0 and spec.comp_axis == 2
        assert spec.outboard_sign == (+1 if key[0] == 0 else -1)
        assert spec.n_cells_outboard == (3 if key[1] == 0 else 6)
        assert (spec.e_lo, spec.e_hi) == (0, 2)
        assert spec.third_index == PADDED_Y_10MM_INDEX
        assert (spec.u_lo_leg, spec.u_hi_leg) == (22, 34)
        assert (spec.v_lo_leg, spec.v_hi_leg) == (1, 3)
        assert (spec.u_span_lo, spec.u_span_hi) == (23, 35)
        assert (spec.v_span_lo, spec.v_span_hi) == (2, 4)
        assert spec.hu_component == "hy" and spec.hv_component == "hz"

    for _, accs in rp:
        assert len(accs) == 3
        for a in accs:
            assert np.asarray(a).shape == (len(_FREQS),)
            assert np.all(np.isfinite(np.asarray(a)))


def test_default_path_registers_no_planes():
    raw = _raw_drive(_build_thru())
    assert raw["wire_refplane"] is None


def test_refplane_crossing_guard_rejects_planes_past_other_port():
    """N large enough to reach past the far port must fail loudly."""
    CROSSING_PLANE_CELLS = 17
    assert 2 * CROSSING_PLANE_CELLS * _DX > _L, (
        "crossing plane setup must reach past the far port")
    sim = _build_thru(reference_plane_cells=CROSSING_PLANE_CELLS)
    with pytest.raises(ValueError, match="reach past another port"):
        _raw_drive(sim)


def test_refplane_requires_pec_trace_at_plane():
    """Planes pointing AWAY from the line (wrong direction) find no trace
    cross-section and must fail loudly, not measure vacuum.

    The trace x/y sizes are solved +2.059%/+7% off the drawing by the preflight effective-size rule, so the lock keeps the declared geometry on purpose.
    """
    sim = Simulation(
        snap="declared",
        freq_max=10e9, domain=_DOMAIN, dx=_DX,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        cpml_layers=8,
    )
    sim.add_thin_conductor(
        Box((_X1 - _DX, _Y_MID - _W / 2, _H),
            (_X2 + _DX, _Y_MID + _W / 2, _H)),
        sigma_bulk=5.8e7,
    )
    pulse = GaussianPulse(f0=5e9, bandwidth=0.8)
    sim.add_port(position=(_X1, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="+x",
                 reference_plane_cells=5)
    sim.add_port(position=(_X2, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="+x",
                 reference_plane_cells=3)
    with pytest.raises(ValueError, match="no conductor found"):
        _raw_drive(sim)


def test_forward_bitwise_unaffected_by_optin():
    """#2454: the former bitwise lock pinned an accepted, dropped input."""
    with pytest.raises(ValueError) as error:
        _build_thru(reference_plane_cells=3).forward(
            n_steps=64, port_s11_freqs=_FREQS, skip_preflight=True)
    assert str(error.value) == (
        "forward() does not form reference-plane S-parameters: "
        "add_port(reference_plane_cells=...) is set on port 0; "
        "use run(compute_s_params=True) for reference-plane S, "
        "or remove the option for forward()")


def test_run_short_diagonals_byte_frozen_offdiagonals_move():
    """run(compute_s_params=True) wiring at 64 steps: the refplane-opted
    run's diagonals stay on the BYTE-FROZEN legacy per-cell path while the
    off-diagonals move (the plane path is actually live).

    RE-PINNED for issue #764 (written provenance): this test used to
    assert the opted diagonals bitwise EQUAL to the default run's — true
    while both paths shared the legacy per-cell diagonal.  #764 moved the
    DEFAULT run's driven diagonal to the whole-port physical reflection
    S_jj = (V_port - Z0*I)/(V_port + Z0*I), while the #313 refplane
    decomposer's diagonals are documented byte-frozen legacy — so the two
    paths now intentionally DIFFER on the diagonal (the mixed-frame state
    is documented in decompose_wire_s_matrix; a future "unification" that
    silently re-equalizes them would re-break one side or the other and
    must red this test).  64 steps is a plumbing witness, not physics —
    magnitudes are gated in the SLOW lane below."""
    r_default = _build_thru().run(
        n_steps=64, compute_s_params=True, s_param_freqs=_FREQS,
        skip_preflight=True)
    r_opted = _build_thru(reference_plane_cells=3).run(
        n_steps=64, compute_s_params=True, s_param_freqs=_FREQS,
        skip_preflight=True)
    S0 = np.asarray(r_default.s_params)
    S1 = np.asarray(r_opted.s_params)
    assert S0.shape == S1.shape == (2, 2, len(_FREQS))
    assert S1[0, 0].tobytes() != S0[0, 0].tobytes(), (
        "S11 diagonals re-converged — either the refplane path lost its "
        "byte-frozen legacy diagonal or the default path lost the #764 "
        "whole-port driven diagonal")
    assert S1[1, 1].tobytes() != S0[1, 1].tobytes(), (
        "S22 diagonals re-converged — see the S11 message")
    assert S1[1, 0].tobytes() != S0[1, 0].tobytes(), (
        "S21 did not move — plane path not live on run()")
    assert S1[0, 1].tobytes() != S0[0, 1].tobytes(), (
        "S12 did not move — plane path not live on run()")


def test_driver_vi_dump_with_planes_fails_loudly():
    from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
    sim = _build_thru(reference_plane_cells=3)
    with pytest.raises(NotImplementedError, match="return_vi_dump"):
        compute_lumped_wire_s_matrix_via_scan(
            sim, _FREQS, n_steps=64, return_vi_dump=True)



def _decompose(s, **kw):
    return decompose_wire_s_matrix_with_reference_planes(
        s["v_all"], s["i_all"], s["z0"], s["counts"],
        plane_v=s["plane_v"], plane_im=s["plane_im"], plane_ip=s["plane_ip"],
        plane_enabled=np.array([True, True]),
        plane_offsets=np.array([s["n"], s["n"]]),
        outboard_signs=np.array([1, -1]),
        freqs=s["freqs"], dt=s["dt"], dx=s["dx"], **kw)


def test_two_plane_zc_flags_total_reflection_singular_bins():
    """Two planes symmetric about a standing-wave zero or maximum of a
    total reflection give V1^2 = V2^2 and I1^2 = I2^2 at the same bin, so
    the two-plane quotient is 0/0 and a departure from ideal waves would
    decide Zc.  Those bins must come back NaN with an AccuracyWarning
    instead of a noise-driven phase.  A matched line stays finite and
    silent."""
    import warnings as _w
    from rfx.errors import AccuracyWarning

    freqs = _FREQS
    w = 2 * np.pi * freqs
    dt = 9.6e-13
    zc_true = 48.3
    beta = SYNTHETIC_SLOW_WAVE_RATIO * w / C0
    field, _ = _synthetic_line(freqs, zc_true, beta, dt)
    f0 = (1.0 + 0.3j) * np.ones_like(w, dtype=np.complex128)

    # Total reflection (g = f): V = 2 f cos(beta x), I = -2j f sin(beta x)/Zc.
    # Planes at +a and -a sit symmetrically about the voltage maximum at x=0.
    a = 3 * _DX
    v1, i1 = field(a, f0, f0)
    v2, i2 = field(-a, f0, f0)
    assert np.max(np.abs(v1 ** 2 - v2 ** 2)) < 1e-12 * np.max(np.abs(v1) ** 2)
    assert np.max(np.abs(i1 ** 2 - i2 ** 2)) < 1e-12 * np.max(np.abs(i1) ** 2)
    with pytest.warns(AccuracyWarning, match="Zc is undefined at"):
        zc_total = refplane_zc_two_plane(v1, i1, v2, i2)
    assert np.all(np.isnan(zc_total)), zc_total

    # Matched line (no reflection) with the same plane-pair construction:
    # every bin is well defined, Zc is recovered, and nothing is warned.
    d = 3 * _DX
    v1m, i1m = field(d, f0, 0.0 * f0)
    v2m, i2m = field(2 * d, f0, 0.0 * f0)
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        zc_match = refplane_zc_two_plane(v1m, i1m, v2m, i2m)
    assert not [r for r in rec if issubclass(r.category, AccuracyWarning)], (
        [str(r.message) for r in rec])
    assert np.all(np.isfinite(zc_match)), zc_match
    assert np.max(np.abs(zc_match - zc_true)) < 1e-9, zc_match


def test_zc_witness_warns_on_contaminated_synthetic_line():
    """A synthetic line whose measured Zc carries the N=3 near-field
    signature (Im/Re = 8.2%, the measured contaminated class) must warn,
    naming the near-field mechanism and the reference_plane_cells fix."""
    s = _two_port_synthetic(gamma_load=0.0,
                            zc_true=48.3 * (1.0 + 0.082j))
    with pytest.warns(UserWarning,
                      match=r"Im\(Zc\)/Re\(Zc\).*NEAR FIELD"):
        _decompose(s)


def test_zc_witness_boundary_class_silent_at_one_percent():
    """Im/Re = 1.2% is the measured CLEAN class (N=10) — below the 3%
    class boundary, no warning."""
    s = _two_port_synthetic(gamma_load=0.0,
                            zc_true=48.3 * (1.0 + 0.012j))
    import warnings as _w
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        _decompose(s)
    assert not [r for r in rec if "Im(Zc)" in str(r.message)], (
        "Zc witness warned inside the measured clean class")


def test_zc_witness_silent_on_clean_line():
    """The clean real-Zc synthetic emits no warning at all."""
    s = _two_port_synthetic(gamma_load=0.0)
    import warnings as _w
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        _decompose(s)
    assert not rec, [str(r.message) for r in rec]


def test_beta_wrap_guard_rejects_band_edge():
    """Per-bin |beta|*N*dx above 0.9*pi (phase wrap ambiguity between the
    plane pair) must fail loudly, telling the user to reduce N or the top
    frequency."""
    d = 3 * _DX
    w = 2 * np.pi * _FREQS
    beta_bad = (0.95 * np.pi / d) * np.ones_like(w)
    s = _two_port_synthetic(gamma_load=0.0, beta_true=beta_bad)
    with pytest.raises(ValueError, match=r"phase-wrap.*Reduce"):
        _decompose(s)


def test_beta_guard_rejects_nonpositive_beta():
    """A non-positive measured beta (wrong-way phase progression — a wrap
    or a broken measurement, never a physical forward wave) must fail
    loudly rather than de-embed with it."""
    w = 2 * np.pi * _FREQS
    s = _two_port_synthetic(gamma_load=0.0, beta_true=-1.055 * w / C0)
    with pytest.raises(ValueError, match="non-positive"):
        _decompose(s)



def test_preflight_near_field_advisory_below_n10():
    report = _build_thru(reference_plane_cells=3).preflight()
    near = report.by_code("refplane_near_field")
    assert near, f"expected refplane_near_field, got {[i.code for i in report]}"
    assert any("8.2%" in i for i in near)
    assert not report.by_code("refplane_partial_optin"), (
        "both ports opted in — partial-opt-in advisory must not fire")


def test_preflight_partial_optin_advisory():
    """Opting in only ONE of two wire ports leaves the off-diagonals on
    the legacy path silently — preflight must say so.

    The trace x/y sizes are solved +2.059%/+7% off the drawing by the preflight effective-size rule, so the lock keeps the declared geometry on purpose.
    """
    sim = Simulation(snap="declared",
        freq_max=10e9, domain=_DOMAIN, dx=_DX,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        cpml_layers=8,
    )
    sim.add_thin_conductor(
        Box((_X1 - _DX, _Y_MID - _W / 2, _H),
            (_X2 + _DX, _Y_MID + _W / 2, _H)),
        sigma_bulk=5.8e7,
    )
    pulse = GaussianPulse(f0=5e9, bandwidth=0.8)
    sim.add_port(position=(_X1, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="-x",
                 reference_plane_cells=10)
    sim.add_port(position=(_X2, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="+x")
    report = sim.preflight()
    partial = report.by_code("refplane_partial_optin")
    assert partial, (
        f"expected refplane_partial_optin, got {[i.code for i in report]}")
    assert any("legacy" in i for i in partial)


def test_preflight_silent_at_n10_all_opted():
    report = _build_thru(reference_plane_cells=10).preflight()
    assert not report.by_code("refplane_near_field")
    assert not report.by_code("refplane_partial_optin")


def test_preflight_silent_without_optin():
    report = _build_thru().preflight()
    assert not report.by_code("refplane_near_field")
    assert not report.by_code("refplane_partial_optin")



def test_nonuniform_lane_end_to_end_raises():
    """A real graded dz_profile routed through run(compute_s_params=True)
    hits the NU lane and must raise, not silently return legacy
    off-diagonals (end-to-end witness for the unit-level guard above).

    The trace x/y sizes are solved +2.059%/+7% off the drawing by the preflight effective-size rule, so the lock keeps the declared geometry on purpose.
    """
    dz = np.concatenate([np.full(10, 0.4e-3), np.full(12, 0.5e-3)])
    assert abs(float(np.sum(dz)) - _DOMAIN[2]) < 1e-12
    sim = Simulation(snap="declared",
        freq_max=10e9, domain=_DOMAIN, dx=_DX, dz_profile=dz,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        cpml_layers=8,
    )
    sim.add_thin_conductor(
        Box((_X1 - _DX, _Y_MID - _W / 2, _H),
            (_X2 + _DX, _Y_MID + _W / 2, _H)),
        sigma_bulk=5.8e7,
    )
    pulse = GaussianPulse(f0=5e9, bandwidth=0.8)
    sim.add_port(position=(_X1, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="-x",
                 reference_plane_cells=3)
    sim.add_port(position=(_X2, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="+x",
                 reference_plane_cells=3, excite=False)
    with pytest.raises(NotImplementedError, match="uniform single-device"):
        sim.run(n_steps=8, compute_s_params=True, s_param_freqs=_FREQS,
                skip_preflight=True)


_REFPLANE_N = 10

_REFEREE_S21 = np.array([1.0066, 1.0052, 1.0033, 1.0007, 0.99775,
                         0.99441, 0.99093, 0.98751, 0.98431])

_S21_REFEREE_RESID_BAND = (-0.025, 0.010)
_S21_LEGACY_BAND_HI = 0.85
_RECIP_REL_MAX = 0.02
_ZC_RE_BAND = (46.0, 50.5)
_ZC_IM_OVER_RE_MAX = 0.03
_BETA_OVER_WC_BAND = (1.00, 1.05)
_PHASE_DEEMBED_MAX_RAD = 0.02
_MIXED_SV_MAX = 1.08
_ENERGY_ROW_MAX = 1.02


@pytest.fixture(scope="module")
def refplane_thru():
    """Opted thru through the production driver (~2.5 min);
    quotes preflight verbatim; returns (S complex128, diagnostics).

    The numerical lock depends on the realized foil, not an advisory census.
    """
    from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
    assert min(_REFPLANE_N, _L / _DX - 2 * _REFPLANE_N) >= 10, (
        "reference planes need ten cells from every port for clean line constants")
    sim = _build_thru(reference_plane_cells=_REFPLANE_N)
    report = sim.preflight()
    issues = [str(i) for i in report]
    for msg in issues:
        print(f"\n[refplane thru] preflight (verbatim): {msg}")
    errors = [str(i) for i in report if i.severity == "error"]
    assert not errors, errors
    _assert_thru_trace_realization(sim)
    S, freqs, diag = compute_lumped_wire_s_matrix_via_scan(
        sim, _FREQS, n_steps=_N_STEPS, return_refplane_diagnostics=True)
    S = np.asarray(S).astype(np.complex128)
    assert S.shape == (2, 2, len(_FREQS))
    assert np.all(np.isfinite(S))
    with np.printoptions(precision=5, suppress=False):
        print(f"[refplane thru] |S21|={np.abs(S[1, 0])}")
        print(f"[refplane thru] |S21|/referee={np.abs(S[1, 0]) / _REFEREE_S21}")
        print(f"[refplane thru] Zc0={diag['zc'][0]}")
        print(f"[refplane thru] Zc1={diag['zc'][1]}")
        w = 2 * np.pi * _FREQS
        print(f"[refplane thru] beta0/(w/c)={diag['beta'][0] / (w / C0)}")
        print(f"[refplane thru] beta1/(w/c)={diag['beta'][1] / (w / C0)}")
    return S, diag


def test_refplane_thru_s21_tracks_box_referee(refplane_thru):
    """Plane-path |S21| within the Phase-0 closed-box referee class.

    HONESTY LABEL: gate band [-2.5%, +1%] per bin against the Phase-0
    referee = the Phase-0 reference-plane-architecture residual class
    (arch |S21| landed within 2.5% of the box referee at all bins);
    measured here -0.82%..-0.18%. Referee-consistency on the canonical
    thru — the external openEMS thru remains the final gate (#313)."""
    S, _ = refplane_thru
    resid = np.abs(S[1, 0]) / _REFEREE_S21 - 1.0
    lo, hi = _S21_REFEREE_RESID_BAND
    assert np.all(resid >= lo) and np.all(resid <= hi), (
        f"plane-path |S21| left the Phase-0 referee class: resid={resid}")


def test_refplane_thru_leaves_legacy_lock_band_loudly(refplane_thru):
    """LOUD RE-BASELINE (issue #313 falsifier item 8): the plane path
    must move |S21| OUT of the committed legacy regression-lock band
    ([0.35, 0.85] in test_lumped_twoport_vi_validation_battery.py, the
    shipped kappa(f)=1.49-1.86 deflation envelope). If this fails, the
    plane path stopped moving the number and the whole lane is void."""
    S, _ = refplane_thru
    s21 = np.abs(S[1, 0])
    assert s21.min() > _S21_LEGACY_BAND_HI, (
        f"plane-path |S21| fell back into the legacy deflation band: "
        f"min={s21.min():.4f} <= {_S21_LEGACY_BAND_HI} — the drive-side "
        "kappa deflation returned (issue #313)")


def test_refplane_thru_reciprocity(refplane_thru):
    """S21 vs S12 on the symmetric thru (measured <= 0.38% rel)."""
    S, _ = refplane_thru
    rel = np.abs(S[1, 0] - S[0, 1]) / np.abs(S[1, 0])
    assert np.all(rel <= _RECIP_REL_MAX), f"reciprocity broke: {rel}"


def test_refplane_thru_measured_line_constants(refplane_thru):
    """Measured Zc and beta land in the Phase-0 mid-line class.

    Zc gate [46.0, 50.5] ohm: measured 47.94-48.62 here; Phase-0
    mid-line pair (13/19 mm) measured 47.85-48.63; the Phase-0 data's
    pair-to-pair spread across plane pairs is 44.5-51.0 ohm (the open
    radiating microstrip is not a perfect two-wave line), so the band is
    a placement-sensitive consistency gate, not a universal constant.
    beta/(w/c) gate [1.00, 1.05] since #931: measured 1.01115-1.02432
    (VESSL 369367259283) with the trace declared a foil. The retired band
    was [1.03, 1.08] on 1.0465-1.0589, measured through a 0.5 mm-THICK
    trace; Phase-0 read 1.048-1.061 on the same thick geometry. The slow
    wave is attributed PHYSICAL for this open line by the one dx/2
    mechanism check (excess dx-stable, ratio 0.97) — and the excess
    dropped x0.38 when the thickness it was attributed to went away, which
    is that attribution being tested rather than restated. The floor is the
    vacuum limit, not a fitted number: this gate cannot be satisfied by a
    wave faster than c."""
    _, diag = refplane_thru
    w = 2 * np.pi * _FREQS
    for p in (0, 1):
        zc = diag["zc"][p]
        assert np.all(zc.real >= _ZC_RE_BAND[0]) \
            and np.all(zc.real <= _ZC_RE_BAND[1]), (
                f"port {p} Zc left the measured class: {zc.real}")
        assert np.all(np.abs(zc.imag / zc.real) <= _ZC_IM_OVER_RE_MAX), (
            f"port {p} Zc Im/Re too large: {zc.imag / zc.real}")
        b = diag["beta"][p] / (w / C0)
        assert np.all(b >= _BETA_OVER_WC_BAND[0]) \
            and np.all(b <= _BETA_OVER_WC_BAND[1]), (
                f"port {p} beta/(w/c) left the measured class: {b}")


def test_refplane_thru_deembedded_phase_tracks_measured_beta(refplane_thru):
    """arg(S21) after de-embedding = -beta_meas*L to sub-milliradian
    (measured <= 8.4e-4 rad; gate 0.02 rad, ~24x margin). This is the
    de-embed self-consistency witness: the port-plane-referenced thru
    phase must equal the measured line phase over the port spacing."""
    S, diag = refplane_thru
    beta_avg = 0.5 * (diag["beta"][0] + diag["beta"][1])
    dev = np.angle(S[1, 0] * np.exp(1j * beta_avg * _L))
    assert np.all(np.abs(dev) <= _PHASE_DEEMBED_MAX_RAD), (
        f"de-embedded S21 phase left the measured-beta track: {dev}")


def test_refplane_thru_energy_and_passivity_labeled(refplane_thru):
    """Energy/passivity envelope of the MIXED matrix — honesty label.

    The matrix mixes byte-frozen legacy diagonals with plane-referenced
    off-diagonals (separately calibrated), and the Phase-0 box referee
    itself reads sqrt(P_abs/P_launch) up to 1.0066 at 3 GHz (~1-3%
    flux-accounting envelope: residual box leakage + finite DFT). Small
    >1 excursions of the singular values (measured max 1.0663 post-#318;
    was 1.0299 — the smaller feed-post diagonal re-phases against the
    ~0.99 plane off-diagonals) are that accounting envelope, NOT
    validated gain — this gate bounds the envelope, it does not certify
    passivity. Row energy |S11|^2+|S21|^2 measured <= 0.99995 (#318)."""
    S, _ = refplane_thru
    sv = np.array([np.linalg.svd(S[:, :, k], compute_uv=False)[0]
                   for k in range(len(_FREQS))])
    assert np.all(sv <= _MIXED_SV_MAX), f"singular values blew up: {sv}"
    en = np.abs(S[0, 0]) ** 2 + np.abs(S[1, 0]) ** 2
    assert np.all(en <= _ENERGY_ROW_MAX), f"row energy blew up: {en}"
