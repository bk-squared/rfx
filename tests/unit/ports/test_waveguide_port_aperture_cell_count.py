"""The waveguide port solves its transverse mode on the GUIDE's cells.

``WaveguidePort.u_slice`` / ``.v_slice`` are NODE-index spans: both builders
report the physical aperture as ``(hi - lo - 1) * d``
(``rfx/api/_compile.py::_range_to_slice``,
``rfx/runners/nonuniform.py::_range_to_slice_nu``). Everything inside
``init_waveguide_port`` past the unpack is CELL-centred — ``u_widths`` are cell
widths, ``u_coords`` are cell centres, and
``_galerkin_stiffness_mass_1d`` puts one unknown per cell — so an ``N``-cell
guide must give an ``N``-unknown transverse operator.

Reading the node span as a cell count built the operator on ``N + 1`` cells and
put ``WaveguidePortConfig.f_cutoff`` — the cutoff ``_compute_beta`` uses for the
reference-plane rotation and ``_compute_mode_impedance`` uses for Z_TE — on a
guide one cell wider than the walls make. On WR-90 at ``dx = a/36`` that is
6.378 GHz instead of 6.555 GHz, a 2.7 % error that grows to 10 % at
``dx = a/9``.

Each check below fails on the pre-correction code:

1. the cell count and the width sum,
2. ``f_cutoff`` against the closed form for the ``N``-cell discrete Neumann
   operator, with the ``N + 1`` value asserted to be a DIFFERENT number so the
   comparison cannot pass by coincidence,
3. the stored profile shape against the plane-indexer window, so the aperture
   the solver templates and the aperture the extractor slices stay one object.

#931, unchanged and deliberately so. The walls here are DOMAIN-BOUNDARY PEC
(``BoundarySpec`` faces), which the lattice ownership contract fences out of
itself (§1.8): a boundary is not a body, and ``apply_pec`` keeps zeroing
E_tan on the face planes at index 0 and N. Nothing in this file moves.

It is worth saying why the fence is consistent rather than an exemption. The
arithmetic this file pins — walls on node planes, N cells between N+1 planes,
aperture ``(hi - lo - 1) * d`` — IS the contract's sheet rule (§1.3) evaluated
on the two bounding planes: an E component is PEC iff its own location lies in
the closed conductor region. So boundary PEC was already the repo's node-plane
reading of a wall, years before the contract wrote it down, and that is the
precedent the sheet declaration generalizes rather than contradicts. A guide
walled with PEC *Boxes* instead reaches the same numbers through §1.2, because
a volume's drawn face is a wall too — measured on
``test_port_aperture_rasterization.py::test_sub_aperture_walls_are_realized_where_they_are_drawn``,
where two drawn blocks leave the drawn 40.0 mm exactly.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.stepping.waveguide_source import _plane_indexer

C0 = 299_792_458.0
A_WR90 = 0.02286
B_WR90 = 0.01016
FREQS = jnp.asarray([9.0e9, 10.0e9, 11.0e9])

LADDER = ((9, 0.00254), (18, 0.00127), (36, 0.000635))


def _sim(dx: float, *, y_range=None, z_range=None) -> Simulation:
    assert (math.isclose(A_WR90 / dx, round(A_WR90 / dx), rel_tol=1e-12)
            and math.isclose(B_WR90 / dx, round(B_WR90 / dx), rel_tol=1e-12)), \
        "waveguide fixture pitch must divide both aperture walls"
    sim = Simulation(
        freq_max=11.6e9,
        domain=(0.12192, A_WR90, B_WR90),
        dx=dx,
        boundary=BoundarySpec(x="cpml", y=Boundary(lo="pec", hi="pec"),
                              z=Boundary(lo="pec", hi="pec")),
        cpml_layers=10,
    )
    sim.add_waveguide_port(0.0127, direction="+x", mode=(1, 0), mode_type="TE",
                           freqs=FREQS, f0=10e9, bandwidth=0.5, name="left",
                           y_range=y_range, z_range=z_range)
    return sim


def _cfg(sim: Simulation):
    grid = sim._build_grid()
    return grid, sim._build_waveguide_port_config(
        sim._waveguide_ports[0], grid, FREQS, int(grid.num_timesteps(4.0)))


def _discrete_neumann_cutoff_hz(n_cells: int, dx: float) -> float:
    """First non-zero eigenvalue of the 1-D cell-centred Neumann operator on
    ``n_cells`` uniform cells: ``kc = (2/dx)·sin(π/(2N))``. This is the TE10
    cutoff of the guide the Yee grid actually propagates in — it tends to
    ``c/2a`` as ``N → ∞`` and sits BELOW it at any finite N."""
    return (2.0 / dx) * math.sin(math.pi / (2 * n_cells)) * C0 / (2.0 * math.pi)


@pytest.mark.parametrize("n_cells,dx", LADDER, ids=[f"a_over_{n}" for n, _ in LADDER])
def test_transverse_operator_is_built_on_the_guides_own_cells(n_cells, dx):
    grid, cfg = _cfg(_sim(dx))
    n_v = int(round(B_WR90 / dx))

    assert grid.ny == n_cells + 1, (grid.ny, n_cells)
    assert grid.nz == n_v + 1, (grid.nz, n_v)
    assert (cfg.u_hi - cfg.u_lo) == n_cells, (cfg.u_lo, cfg.u_hi, n_cells)
    assert (cfg.v_hi - cfg.v_lo) == n_v, (cfg.v_lo, cfg.v_hi, n_v)

    u_w = np.asarray(cfg.u_widths, dtype=np.float64)
    v_w = np.asarray(cfg.v_widths, dtype=np.float64)
    assert u_w.size == n_cells and v_w.size == n_v
    assert float(u_w.sum()) == pytest.approx(cfg.a, rel=1e-6)
    assert float(v_w.sum()) == pytest.approx(cfg.b, rel=1e-6)


@pytest.mark.parametrize("n_cells,dx", LADDER, ids=[f"a_over_{n}" for n, _ in LADDER])
def test_port_cutoff_is_the_discrete_cutoff_of_the_n_cell_guide(n_cells, dx):
    """The two candidate cutoffs must be far apart because otherwise the comparison would pass whichever operator was built."""
    _, cfg = _cfg(_sim(dx))
    fc_n = _discrete_neumann_cutoff_hz(n_cells, dx)
    fc_n_plus_1 = _discrete_neumann_cutoff_hz(n_cells + 1, dx)
    assert abs(fc_n - fc_n_plus_1) / fc_n > 0.02, (fc_n, fc_n_plus_1)
    assert float(cfg.f_cutoff) == pytest.approx(fc_n, rel=1e-9), (
        f"N={n_cells}: port carries {cfg.f_cutoff:.6e} Hz; the N-cell guide is "
        f"{fc_n:.6e} Hz and an (N+1)-cell aperture would be {fc_n_plus_1:.6e} Hz")
    assert float(cfg.f_cutoff) < C0 / (2.0 * A_WR90)


@pytest.mark.parametrize("n_cells,dx", LADDER, ids=[f"a_over_{n}" for n, _ in LADDER])
def test_profile_shape_equals_the_plane_indexer_window(n_cells, dx):
    grid, cfg = _cfg(_sim(dx))
    idx = _plane_indexer(cfg)
    window = np.zeros(grid.shape)[idx].shape
    for name in ("ey_profile", "ez_profile", "hy_profile", "hz_profile"):
        assert tuple(np.asarray(getattr(cfg, name)).shape) == window, name
    assert tuple(np.asarray(cfg.aperture_dA).shape) == window


def test_explicit_full_width_range_gives_the_same_cell_count():
    """An explicit ``y_range=(0, a)`` resolves to the same node span as the
    default branch, so it must also solve on N cells — it was the obvious
    workaround for the (N+1) cutoff and never was one."""
    n_cells, dx = 18, 0.00127
    _, default = _cfg(_sim(dx))
    _, explicit = _cfg(_sim(dx, y_range=(0.0, A_WR90), z_range=(0.0, B_WR90)))
    assert (explicit.u_hi - explicit.u_lo) == n_cells
    assert float(explicit.f_cutoff) == pytest.approx(float(default.f_cutoff), rel=1e-12)


def _two_ports_on_one_face(dx: float, ranges):
    """Two ports on the same ``+x`` face with the given ``y_range`` pair."""
    sim = Simulation(
        freq_max=11.6e9,
        domain=(0.12192, A_WR90, B_WR90),
        dx=dx,
        boundary=BoundarySpec(x="cpml", y=Boundary(lo="pec", hi="pec"),
                              z=Boundary(lo="pec", hi="pec")),
        cpml_layers=10,
    )
    for i, y_range in enumerate(ranges):
        sim.add_waveguide_port(0.0127, direction="+x", mode=(1, 0), mode_type="TE",
                               freqs=FREQS, f0=10e9, bandwidth=0.5, name=f"p{i}",
                               y_range=y_range, z_range=(0.0, B_WR90))
    grid = sim._build_grid()
    n_steps = int(grid.num_timesteps(4.0))
    return [sim._build_waveguide_port_config(e, grid, FREQS, n_steps)
            for e in sim._waveguide_ports]


def test_abutting_apertures_on_one_face_share_no_cell():
    """Ports that meet at a shared wall node abut; they do not overlap.

    ``compute_waveguide_s_matrix``'s same-face disjointness guard
    (``rfx/api/_sparams.py::_slices_overlap``) compares ``cfg.u_lo/u_hi``, i.e.
    the entries ``_plane_indexer`` slices. Handing it node spans made every
    abutting pair look like a one-entry overlap and rejected it. The spans now
    say what the field arrays say, so the convention is pinned here rather than
    left to be rediscovered: abutting is ``hi_a == lo_b`` exactly, and the node
    spans it came from would have collided.
    The midpoint y_mid = A/2 = 11.43 mm is exactly node 9 of the 18-cell guide at dx = 1.27 mm.
    """
    dx = 0.00127
    y_mid = A_WR90 / 2
    lo_cfg, hi_cfg = _two_ports_on_one_face(dx, [(0.0, y_mid), (y_mid, A_WR90)])

    assert (lo_cfg.u_hi - lo_cfg.u_lo) == 9, (lo_cfg.u_lo, lo_cfg.u_hi)
    assert (hi_cfg.u_hi - hi_cfg.u_lo) == 9, (hi_cfg.u_lo, hi_cfg.u_hi)
    assert (hi_cfg.u_hi - lo_cfg.u_lo) == int(round(A_WR90 / dx))

    assert lo_cfg.u_hi == hi_cfg.u_lo
    assert not (max(lo_cfg.u_lo, hi_cfg.u_lo) < min(lo_cfg.u_hi, hi_cfg.u_hi))
    assert max(lo_cfg.u_lo, hi_cfg.u_lo) < min(lo_cfg.u_hi + 1, hi_cfg.u_hi + 1)


def test_genuinely_overlapping_apertures_still_overlap_as_cell_spans():
    """A real overlap stays a real overlap: the guard is narrowed by one entry,
    not disarmed. Companion to
    ``tests/unit/api/test_api.py::test_waveguide_same_boundary_overlapping_apertures_reject``,
    which asserts the raise itself."""
    dx = 0.00127
    lo_cfg, hi_cfg = _two_ports_on_one_face(
        dx, [(0.0, 12 * dx), (8 * dx, A_WR90)])
    overlap = min(lo_cfg.u_hi, hi_cfg.u_hi) - max(lo_cfg.u_lo, hi_cfg.u_lo)
    assert overlap == 4, (lo_cfg.u_lo, lo_cfg.u_hi, hi_cfg.u_lo, hi_cfg.u_hi)


def test_waveguide_source_pulse_width_and_peak():
    _, cfg = _cfg(_sim(0.00254))
    fwidth = 10e9 * 0.5
    assert cfg.src_tau == pytest.approx(np.sqrt(2) / fwidth, rel=1e-12)
    assert cfg.src_t0 == pytest.approx(5 / fwidth, rel=1e-12)


def test_legacy_aperture_area_uses_transverse_widths():
    from rfx.model.waveguide_modes import _aperture_dA

    _, cfg = _cfg(_sim(LADDER[0][1]))
    cfg = cfg._replace(u_widths=jnp.array([0.2, 0.3]),
                       v_widths=jnp.array([0.4, 0.5, 0.6]),
                       aperture_dA=jnp.zeros((0, 0)))
    np.testing.assert_allclose(_aperture_dA(cfg), [[0.08, 0.10, 0.12],
                                                   [0.12, 0.15, 0.18]])


def test_forward_analytic_te_has_positive_flux():
    from rfx.model.waveguide_modes import _te_mode_profiles

    u = (np.arange(12) + .5) * .002
    v = (np.arange(6) + .5) * .002
    ey, ez, hy, hz = _te_mode_profiles(.024, .012, 1, 1, u, v)
    np.testing.assert_allclose(hy, -ez)
    np.testing.assert_allclose(hz, ey)
    assert np.sum((ey * hz - ez * hy) * .002**2) == pytest.approx(1.)


def test_discrete_te_forward_power_is_positive():
    from rfx.model.waveguide_modes import _discrete_te_mode_profiles

    widths_u = np.full(12, .002)
    widths_v = np.full(6, .002)
    ey, ez, hy, hz, _ = _discrete_te_mode_profiles(.024, .012, 1, 0, widths_u, widths_v)
    assert np.sum((ey * hz - ez * hy) * .002**2) == pytest.approx(1.)


def test_incident_table_uses_the_discrete_guide_cutoff():
    from rfx.model.waveguide_modes import _incident_tables

    dx = LADDER[0][1]
    _, cfg = _cfg(_sim(dx))
    fc = C0 / (np.pi * dx) * np.sin(np.pi / (2 * LADDER[0][0]))
    _, expected_h = _incident_tables(
        f_c=fc, medium=cfg.medium, dt=cfg.dt, dx=cfg.dx,
        dft_total_steps=cfg.dft_total_steps, t0=cfg.src_t0, tau=cfg.src_tau,
        f0=cfg.src_fcen, waveform=cfg.waveform, mode_profile=cfg.mode_profile,
        mode_type=cfg.mode_type, field_dtype=cfg.h_inc_table.dtype)
    np.testing.assert_allclose(cfg.h_inc_table, expected_h, rtol=1e-6, atol=0.)
    assert np.max(np.abs(np.asarray(expected_h))) > 0.
