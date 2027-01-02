"""Locks for CPML pad material extension (issue #627).

``rfx/api/_compile.py``'s ``_assemble_materials`` (mirrored on the
non-uniform mesh by ``rfx/runners/nonuniform.py``'s ``assemble_materials_nu``,
#582) extends the interior-edge ``eps_r``/``sigma``/``mu_r`` slice outward
into the CPML padding so guided modes see an impedance-matched absorber.
#627's review of that mirror found two gaps both assemblers inherited from
the (pre-existing) uniform path:

(a) For a ``Box`` whose hi face lands on (or past) the domain's last
    interior node, ``rfx.geometry.csg.Box``'s deliberately half-open
    ``[lo, hi)`` volume rasterization drops exactly that node from the
    box's own mask, so the naive interior-edge column for a hi-face pad
    read vacuum even though the structure's real material sits one column
    further in. Measured pre-fix on the #582 fixture: x-lo pad eps_r=4.0,
    x-hi pad eps_r=1.0, for a slab spanning the full x extent. **FIXED**
    here, in the shared ``rfx.geometry.rasterize_grid.extend_cpml_pad_materials``.
(b) Lorentz and Drude pole masks are never extended into the pad
    (only the static eps_r/sigma/mu_r are), so such an edge-touching
    material is impedance-matched at DC but not across the band. Debye
    masks are extended: a Debye term has no eps < 0 band. An earlier revision of this change extended pole
    masks the same way as (a); review's controlled discriminator found
    that turns a stable high-Q (Q~60) edge-touching Lorentz-slab
    simulation into a divergent one (20,000-step last/mid energy ratio
    649, vs 0.1557 for the static extension alone with the same pole
    left un-extended — no NaN, no exception, values just grow). Reverted
    in full (no flag, no partial path); tracked with the full factorial,
    mechanism hypothesis, and a separate pole-only-material coverage hole
    the attempted design also had, in issue #636.
    ``test_pole_extension_divergence_repro_636`` below (slow lane; the
    instability onset moved past 8,000 steps after #655 — see its
    docstring for the 2026-08-29 re-baseline) is the physics-level guard
    against silently reintroducing it; the mask-level tests red
    instantly in the fast lane.

The (a) fix is bounded to exactly one column inward on the hi-face
fallback (the rasterizer's per-box shortfall there is deterministically
one node) so a genuine multi-cell vacuum buffer between an interior
structure and the CPML pad — the overwhelmingly common case — is
untouched; that invariant is locked here too (test 4), since an earlier,
rejected design (an unbounded backward scan for "the last non-vacuum
column") would have silently bridged it.

(c) #808 (2026-09): for a LORENTZ or DRUDE column, the hi-face fallback (a)
    promoted the statics anyway, so the pad — and after #655 the dropped
    boundary node itself — carried the material's eps_inf WITHOUT its
    poles: a material no declared model has. That surround moved the
    committed Debye-recovery observable past its gate (pinned 11% error
    -> 32%). The fallback and the #655 write are now gated on the
    combined dispersion-pole mask; lo-face statics still extend (the
    pinned envelope). Locked by the two
    ``test_pole_carrying_column_gets_no_hi_face_static_promotion_*``
    tests.
The ratio assertion in test_pole_extension_stability_lock is not trustworthy if pole masks reach the CPML pads.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, GaussianPulse
from rfx.geometry.csg import Box
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole
from rfx.runners.nonuniform import build_nonuniform_grid, assemble_materials_nu

NA, NB, NZ = 45, 39, 4
DX = 1e-3
F0 = 3e9
DEBYE = DebyePole(delta_eps=1.0, tau=1e-10)
LORENTZ = LorentzPole(omega_0=2e10, delta=2e8, kappa=4e20)


def _build_uniform(*, dispersive=None):
    sim = Simulation(freq_max=2.5 * F0, domain=(NA * DX, NB * DX, NZ * DX),
                      dx=DX, boundary="cpml", cpml_layers=8)
    poles = {None: {}, "debye": dict(debye_poles=[DEBYE]), "lorentz": dict(lorentz_poles=[LORENTZ]),
             "both": dict(debye_poles=[DEBYE], lorentz_poles=[LORENTZ])}[dispersive]
    sim.add_material("slab", eps_r=4.0, **poles)
    sim.add(Box((0.0, 0.0, 0.3 * DX), (NA * DX, NB * DX, 2.0 * DX)), material="slab")
    return sim


def _assemble_uniform(sim):
    grid = sim._build_grid()
    materials, debye_spec, lorentz_spec, pec_mask, *_ = sim._assemble_materials(grid)
    return materials, lorentz_spec or debye_spec, grid.pad_x_lo, grid.pad_x_hi, grid.pad_y_lo, grid.pad_z_lo


def _assemble_nu(sim):
    grid = build_nonuniform_grid(
        sim._freq_max, sim._domain, sim._dx, sim._cpml_layers, None, dtype="float32",
        dx_profile=np.full(NA, DX), dy_profile=np.full(NB, DX),
    )
    materials, debye_spec, lorentz_spec, pec_mask = assemble_materials_nu(sim, grid)
    return materials, lorentz_spec or debye_spec, grid.pad_x_lo, grid.pad_x_hi, grid.pad_y_lo, grid.pad_z_lo


def test_hi_face_pad_matches_lo_face_for_domain_touching_box_uniform():
    """(#627a) x-hi pad must carry the slab's eps_r, not vacuum.
    The interior cell is well away from the y-edge artifact.
    """
    sim = _build_uniform()
    materials, _, plx, phx, ply, plz = _assemble_uniform(sim)
    eps = np.asarray(materials.eps_r)
    j, k = ply + 1, plz + 1
    x_lo = float(eps[plx - 1, j, k])
    x_hi = float(eps[-phx, j, k])
    assert x_lo == 4.0, x_lo
    assert x_hi == x_lo, (
        f"x-hi pad eps_r={x_hi} != x-lo pad eps_r={x_lo}: hi-face pad is not "
        f"impedance-matched (vacuum copied instead of the slab's material)")


def test_hi_face_pad_matches_lo_face_for_domain_touching_box_nu():
    """(#627a) NU mirror of the uniform-path lock above."""
    sim = _build_uniform()
    materials, _, plx, phx, ply, plz = _assemble_nu(sim)
    eps = np.asarray(materials.eps_r)
    j, k = ply + 1, plz + 1
    x_lo = float(eps[plx - 1, j, k])
    x_hi = float(eps[-phx, j, k])
    assert x_lo == 4.0, x_lo
    assert x_hi == x_lo, (
        f"NU x-hi pad eps_r={x_hi} != x-lo pad eps_r={x_lo}")


def test_pole_carrying_column_gets_no_hi_face_static_promotion_uniform():
    """(#808) The dispersive twin of the lock above: for a LORENTZ or DRUDE
    face-touching box, the hi-face fallback must NOT promote the statics.
    The promoted material would carry eps_inf without its poles — a
    material that exists in no declared model. So the hi pad takes the
    background instead and the rasterizer's dropped boundary node stays
    unrepaired. The lo pad deliberately KEEPS the static copy.

    This is the F4 revert-probe guard: it reds if
    the pole gate in extend_cpml_pad_materials is reverted."""
    sim = _build_uniform(dispersive="lorentz")
    materials, _, plx, phx, ply, plz = _assemble_uniform(sim)
    eps = np.asarray(materials.eps_r)
    nx = eps.shape[0]
    j, k = ply + 1, plz + 1
    assert float(eps[plx - 1, j, k]) == 4.0, (
        "x-lo pad must still carry the statics — the lo copy is the "
        "pinned envelope, not part of the #808 gate")
    assert float(eps[-phx, j, k]) == 1.0, (
        f"x-hi pad eps_r={float(eps[-phx, j, k])}: the hi-face fallback "
        f"promoted a pole-carrying column's statics into the pad — the "
        f"#808 eps_inf-without-pole surround is back")
    assert float(eps[nx - phx - 1, j, k]) == 1.0, (
        "the dropped hi-face boundary node was repaired with a pole "
        "material's statics — the #655 write must be gated for pole "
        "columns (#808)")


def test_pole_carrying_column_gets_no_hi_face_static_promotion_nu():
    """(#808) NU mirror of the lock above."""
    sim = _build_uniform(dispersive="lorentz")
    materials, _, plx, phx, ply, plz = _assemble_nu(sim)
    eps = np.asarray(materials.eps_r)
    nx = eps.shape[0]
    j, k = ply + 1, plz + 1
    assert float(eps[plx - 1, j, k]) == 4.0
    assert float(eps[-phx, j, k]) == 1.0, (
        f"NU x-hi pad eps_r={float(eps[-phx, j, k])}: #808 gate missing "
        f"on the non-uniform lane")
    assert float(eps[nx - phx - 1, j, k]) == 1.0


def test_dispersion_poles_are_not_extended_into_the_pad_uniform():
    """(#627b, deliberately NOT fixed) Lock the reverted state: NEITHER
    pad gets the slab's Lorentz pole (THIS face-ending box's rasterized mask
    covers no pad index — its extent stops at the domain face, and pad
    nodes lie beyond it; a box drawn PAST a face DOES rasterize pole cells
    into the pad, see the preflight advisory's overdraw branch — and no
    extension step runs for pole masks, on either face, matching the
    original pre-#582 behaviour). If either count goes nonzero, someone
    re-added pole-mask extension — read the module docstring and
    ``test_pole_extension_stability_lock`` before doing that; the
    extension was reverted because it diverges for a high-Q pole (see
    that test and the CHANGELOG entry for #627). Contrast with the
    static eps_r, which DOES reach both pads (test 1/2 above) — that
    asymmetry is exactly what this test locks."""
    sim = _build_uniform(dispersive="lorentz")
    materials, debye_spec, plx, phx, ply, plz = _assemble_uniform(sim)
    assert debye_spec is not None
    poles, masks = debye_spec
    mask = np.asarray(masks[0])
    n_pad_x_hi = int(mask[-phx:, :, :].sum())
    n_pad_x_lo = int(mask[:plx, :, :].sum())
    assert n_pad_x_lo == 0 and n_pad_x_hi == 0, (
        f"pole cells reached a CPML pad (x-lo={n_pad_x_lo}, "
        f"x-hi={n_pad_x_hi}) — pole-mask extension appears to have been "
        f"reintroduced without the stability question (see "
        f"test_pole_extension_stability_lock) being resolved first")


def test_dispersion_poles_are_not_extended_into_the_pad_nu():
    """(#627b) NU mirror of the uniform-path lock above."""
    sim = _build_uniform(dispersive="lorentz")
    materials, debye_spec, plx, phx, ply, plz = _assemble_nu(sim)
    assert debye_spec is not None
    poles, masks = debye_spec
    mask = np.asarray(masks[0])
    n_pad_x_hi = int(mask[-phx:, :, :].sum())
    n_pad_x_lo = int(mask[:plx, :, :].sum())
    assert n_pad_x_lo == 0 and n_pad_x_hi == 0, (
        f"NU pole cells reached a CPML pad (x-lo={n_pad_x_lo}, "
        f"x-hi={n_pad_x_hi}) — see the uniform-path test's docstring")


def test_genuine_vacuum_buffer_before_cpml_is_not_bridged():
    """A structure that does NOT reach the domain edge (an ordinary interior
    box with several cells of air before the CPML pad — the overwhelmingly
    common simulation layout) must still see a plain-vacuum pad. This is the
    regression guard for the rejected "unbounded scan for the last
    non-vacuum column" design: that alternative would have smeared the
    interior structure's material across the intentional air gap into the
    absorber.
    """
    sim = Simulation(freq_max=2.5 * F0, domain=(NA * DX, NB * DX, NZ * DX),
                      dx=DX, boundary="cpml", cpml_layers=8)
    sim.add_material("slab", eps_r=4.0)
    VACUUM_BOX_START_CELL = 10
    VACUUM_BOX_STOP_CELL = 20
    assert min(VACUUM_BOX_START_CELL, NA - VACUUM_BOX_STOP_CELL, NB - VACUUM_BOX_STOP_CELL) >= 5, "The interior box needs at least five vacuum cells before each transverse CPML pad."
    sim.add(Box((VACUUM_BOX_START_CELL * DX, VACUUM_BOX_START_CELL * DX, 0.3 * DX), (VACUUM_BOX_STOP_CELL * DX, VACUUM_BOX_STOP_CELL * DX, 2.0 * DX)),
            material="slab")
    grid = sim._build_grid()
    materials, *_ = sim._assemble_materials(grid)
    eps = np.asarray(materials.eps_r)
    plx, phx = grid.pad_x_lo, grid.pad_x_hi
    ply, phy = grid.pad_y_lo, grid.pad_y_hi
    plz = grid.pad_z_lo
    k = plz + 1
    VACUUM_PAD_SAMPLE_CELL = 15
    assert VACUUM_BOX_START_CELL <= VACUUM_PAD_SAMPLE_CELL < VACUUM_BOX_STOP_CELL, "Transverse pad samples must lie inside the box to distinguish an unbounded material scan."
    assert float(eps[-phx, ply + VACUUM_PAD_SAMPLE_CELL, k]) == 1.0, (
        "x-hi pad picked up material across a genuine multi-cell vacuum "
        "gap — the hi-face fallback must be bounded to the rasterizer's "
        "documented one-column shortfall, not an unbounded scan")
    assert float(eps[plx + VACUUM_PAD_SAMPLE_CELL, -phy, k]) == 1.0, (
        "y-hi pad picked up material across a genuine multi-cell vacuum gap")


def test_corner_pad_refuses_lo_pad_replica_promotion():
    """(#808 corner sub-rule) The ``poleish`` mask must be REPLICATED through
    the pad passes, not just consulted where the geometry itself rasterized.
    A Lorentz box touching y-lo and z-hi puts a lo-pad STATICS replica of a
    pole column into the y-lo pad (the pinned lo behaviour); the later z
    pass's hi-face fallback then sees that replica as its promotion source
    for the (y-lo, z-hi) CORNER pad. Without the replication the corner pad
    realizes the eps_inf-without-pole chimera (eps_r 4.0); with it the
    corner stays background (1.0).

    This is the guard the sub-rule lacked: scratch-reverting ONLY the
    poleish replication in extend_cpml_pad_materials left every committed
    test green (adjudicated 2026-09-01) — the single-axis fixtures above
    never build a corner whose promotion source is itself a pad replica."""
    nzc = 12
    sim = Simulation(freq_max=2.5 * F0, domain=(NA * DX, NB * DX, nzc * DX),
                     dx=DX, boundary="cpml", cpml_layers=8)
    sim.add_material("slab", eps_r=4.0, lorentz_poles=[LORENTZ])
    sim.add(Box((10 * DX, 0.0, 3 * DX), (20 * DX, 8 * DX, nzc * DX)),
            material="slab")
    grid = sim._build_grid()
    materials, *_ = sim._assemble_materials(grid)
    eps = np.asarray(materials.eps_r)
    ply = grid.pad_y_lo
    phz = grid.pad_z_hi
    nz = eps.shape[2]
    i = grid.pad_x_lo + 15
    assert float(eps[i, ply - 1, grid.pad_z_lo + 5]) == 4.0, (
        "y-lo pad lost the statics replica — that is the pinned lo-face "
        "envelope, not part of the #808 gate")
    assert float(eps[i, ply - 1, nz - phz]) == 1.0, (
        f"corner pad eps_r={float(eps[i, ply - 1, nz - phz])}: the z-hi "
        f"fallback promoted a lo-pad REPLICA of a pole column — the "
        f"poleish replication through the pad passes is gone and the "
        f"corner realizes the #808 eps_inf-without-pole chimera")
    assert float(eps[i, ply + 4, nz - phz]) == 1.0


def test_uniform_and_nu_assemblers_stay_byte_identical_after_the_fix():
    """Extends #582's verified byte-identity property to the #627(a) fix:
    both assemblers must still agree exactly on eps_r/sigma/mu_r and on
    the pole masks.
    """
    for dispersive in (None, "debye", "lorentz", "both"):
        sim_u = _build_uniform(dispersive=dispersive)
        mat_u, debye_u, *_ = _assemble_uniform(sim_u)
        sim_n = _build_uniform(dispersive=dispersive)
        mat_n, debye_n, *_ = _assemble_nu(sim_n)

        assert np.array_equal(np.asarray(mat_u.eps_r), np.asarray(mat_n.eps_r))
        assert np.array_equal(np.asarray(mat_u.sigma), np.asarray(mat_n.sigma))
        assert np.array_equal(np.asarray(mat_u.mu_r), np.asarray(mat_n.mu_r))
        if debye_u is not None:
            _, masks_u = debye_u
            _, masks_n = debye_n
            assert np.array_equal(np.asarray(masks_u[0]), np.asarray(masks_n[0]))


def _debye_box(lo, hi, past, medium="debye", graded=False):
    """A box that touches the faces marked in ``lo`` and ``hi``, or runs past them by more than the absorber."""
    cells = (12, 10, 9)
    kw = {}
    if graded:
        kw = {f"d{a}_profile": DX * np.r_[np.ones(3), np.tile([1.1, .9], 1), np.ones(n - 5)] for a, n in zip("xyz", cells)}
    sim = Simulation(freq_max=4e9, domain=tuple(n * DX for n in cells), dx=DX, boundary="cpml", cpml_layers=8, **kw)
    poles = dict(debye_poles=[DEBYE]) if medium == "debye" else dict(debye_poles=[DEBYE], lorentz_poles=[LORENTZ])
    sim.add_material("slab", eps_r=4.0, **poles)
    reach = 20 * DX if past else 0.
    sim.add(Box(tuple(-reach if f else 3 * DX for f in lo),
                tuple(n * DX + reach if f else (n - 3) * DX for f, n in zip(hi, cells))), material="slab")
    if graded:
        grid = sim._build_nonuniform_grid()
        materials, debye, *_ = assemble_materials_nu(sim, grid)
    else:
        grid = sim._build_grid()
        materials, debye, *_ = sim._assemble_materials(grid)
    return grid, [np.asarray(a) for a in (materials.eps_r, materials.sigma, materials.mu_r, debye[1][0])]


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("lo,hi", [((1, 0, 0), (0, 0, 0)), ((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (0, 1, 0)),
                                   ((0, 0, 0), (1, 1, 1)), ((1, 1, 1), (1, 1, 1))],
                         ids=["low", "high", "low and high edge", "high corner", "all faces"])
def test_a_debye_body_drawn_to_a_face_and_past_it_are_one_model(lo, hi, graded):
    _, to_face = _debye_box(lo, hi, past=False, graded=graded)
    _, past = _debye_box(lo, hi, past=True, graded=graded)
    for a, b in zip(to_face, past):
        np.testing.assert_array_equal(a, b)
    eps, _, _, pole = to_face
    np.testing.assert_array_equal(pole, eps == 4.0)
    for axis in range(3):
        pads = np.moveaxis(pole, axis, 0)
        assert pads[0].any() == bool(lo[axis]) and pads[-1].any() == bool(hi[axis])


def test_a_body_with_both_kinds_of_pole_keeps_them_out_of_the_pad():
    grid, (eps, _, _, pole) = _debye_box((1, 0, 0), (1, 0, 0), past=False, medium="both")
    low, high = grid.pad_x_lo, eps.shape[0] - grid.pad_x_hi
    assert pole[low:high].any() and not pole[:low].any() and not pole[high:].any()
    assert (eps[:low] == 4.0).any() and (eps[high:] == 1.0).all()


@pytest.mark.parametrize("under,over,relaxing", [("both", "plain", [False, True, True, True]),
                                                 ("lorentz", "debye", [True, False, False, False])])
def test_pad_cells_drawn_with_a_lorentz_pole_keep_their_poles(under, over, relaxing):
    """A body past the face lies under another one that ends there."""
    media = {"plain": dict(eps_r=2.0), "debye": dict(eps_r=3.0, debye_poles=[DEBYE]),
             "lorentz": dict(eps_r=4.0, lorentz_poles=[LORENTZ]),
             "both": dict(eps_r=4.0, debye_poles=[DEBYE], lorentz_poles=[LORENTZ])}
    sim = Simulation(freq_max=4e9, domain=(12 * DX, 10 * DX, 9 * DX), dx=DX, boundary="cpml", cpml_layers=4)
    for name in (under, over):
        sim.add_material(name, **media[name])
    sim.add(Box((-3 * DX, 2 * DX, 2 * DX), (5 * DX, 5 * DX, 4 * DX)), material=under)
    sim.add(Box((0.0, 2 * DX, 2 * DX), (5 * DX, 5 * DX, 4 * DX)), material=over)
    _, debye, lorentz, *_ = sim._assemble_materials(sim._build_grid())
    line = [np.asarray(spec[1][0])[:4, 7, 7].tolist() for spec in (debye, lorentz)]
    assert line == [relaxing, [False, True, True, True]]


def _layered(media, bodies):
    sim = Simulation(freq_max=4e9, domain=(12 * DX, 10 * DX, 9 * DX), dx=DX, boundary="cpml", cpml_layers=4)
    for name, values in media.items():
        sim.add_material(name, **values)
    for name, lo, hi in bodies:
        sim.add(Box(tuple(v * DX for v in lo), tuple(v * DX for v in hi)), material=name)
    materials, debye, *_ = sim._assemble_materials(sim._build_grid())
    return [np.asarray(materials.eps_r)] + [np.asarray(m) for m in (debye[1] if debye else ())]


def test_a_debye_body_to_the_faces_over_air_continues_like_one_drawn_past_them():
    media = {"air": dict(eps_r=1.0), "water": dict(eps_r=4.9, debye_poles=[DEBYE])}
    air = ("air", (-20,) * 3, (30,) * 3)
    to_face = _layered(media, [air, ("water", (0, 0, 2), (12, 10, 4))])
    past = _layered(media, [air, ("water", (-20, -20, 2), (30, 30, 4))])
    for a, b in zip(to_face, past, strict=True):
        np.testing.assert_array_equal(a, b)
    assert to_face[1][-1, -1, 7]


def test_a_plain_body_over_a_drude_film_fills_the_corner_of_two_high_absorbers():
    media = {"film": dict(eps_r=1.0, lorentz_poles=[LorentzPole(omega_0=0.0, delta=1e9, kappa=1e20)]),
             "plain": dict(eps_r=3.0)}
    eps_r, = _layered(media, [("film", (2, 2, 2), (30, 10, 4)), ("plain", (2, 2, 2), (12, 10, 4))])
    np.testing.assert_array_equal(eps_r[-5:, -5:, 7], 3.0)


def test_a_debye_slab_to_the_side_absorbers_under_a_plane_wave_is_the_periodic_slab():
    """The slab is uniform through the side absorbers, which the open plane wave replaces by periodic sides."""
    from rfx.boundaries.spec import BoundarySpec

    def record(boundary, graded):
        sim = Simulation(freq_max=10e9, domain=(30 * DX, 8 * DX, 8 * DX), dx=DX, cpml_layers=8, boundary=boundary,
                         **({"dz_profile": np.full(8, DX)} if graded else {}))
        sim.add_material("slab", eps_r=2.0, debye_poles=[DEBYE])
        sim.add(Box((14 * DX, 0.0, 0.0), (18 * DX, 8 * DX, 8 * DX)), material="slab")
        sim.add_tfsf_source(f0=5e9, bandwidth=0.5, margin=3, polarization="ez", direction="+x")
        for x in (8, 25):
            sim.add_probe((x * DX, 4 * DX, 4 * DX), "ez")
        return np.asarray(sim.run(n_steps=600, skip_preflight=True, compute_s_params=False).time_series)

    periodic = record(BoundarySpec(x="cpml", y="periodic", z="periodic"), False)
    assert np.abs(periodic).max(axis=0).min() > 0.1
    bar = 1.2e-7 * np.cumsum(np.abs(periodic).max(axis=1))[:, None]
    for graded in (False, True):
        assert np.all(np.abs(record("cpml", graded) - periodic) <= bar)


def test_a_batched_permittivity_leaves_the_debye_masks_concrete():
    """Traced occupancy would allocate the polarization on the whole grid and refuse a many-pole laminate."""
    import jax

    from rfx.core.jax_utils import is_tracer
    seen = []

    def cells(eps):
        sim = Simulation(freq_max=4e9, domain=(12 * DX, 10 * DX, 9 * DX), dx=DX, boundary="cpml", cpml_layers=4)
        sim.add_material("slab", eps_r=4.0, debye_poles=[DEBYE])
        sim.add_material("part", eps_r=eps)
        sim.add(Box((0.0, 0.0, 2 * DX), (12 * DX, 10 * DX, 4 * DX)), material="slab")
        sim.add(Box((4 * DX, 4 * DX, 4 * DX), (8 * DX, 6 * DX, 6 * DX)), material="part")
        materials, debye, *_ = sim._assemble_materials(sim._build_grid())
        seen.append(debye[1][0])
        return materials.eps_r

    batched = jax.vmap(cells)(jnp.array([6.0, 9.0]))
    assert not is_tracer(seen[0])
    np.testing.assert_array_equal(np.asarray(batched[1]), np.asarray(cells(9.0)))
    np.testing.assert_array_equal(np.asarray(seen[0]), np.asarray(seen[1]))


def test_a_debye_body_at_either_face_does_not_reflect():
    """Water fills the line. Statics alone in the absorber return -4 dB at the low face and -2 dB at the high one."""
    from rfx.boundaries.spec import BoundarySpec

    def record(length, source, probe):
        sim = Simulation(freq_max=4e9, domain=(length * DX, 3 * DX, 3 * DX), dx=DX, cpml_layers=16,
                         boundary=BoundarySpec(x="cpml", y="pec", z="pmc"))
        sim.add_material("water", eps_r=4.9, debye_poles=[DebyePole(delta_eps=74.1, tau=8.3e-12)])
        sim.add(Box((0., 0., 0.), (length * DX, 3 * DX, 3 * DX)), material="water")
        sim.add_source((source * DX, DX, DX), "ey", waveform=GaussianPulse(1.5e9, 1.), amplitude_kind="current")
        sim.add_probe((probe * DX, DX, DX), "ey")
        result = sim.run(n_steps=3000, compute_s_params=False, skip_preflight=True)
        t = (np.arange(3000) + 1) * float(result.grid.dt)
        return np.exp(-2j * np.pi * np.array([1e9, 1.5e9, 2e9])[:, None] * t) @ np.asarray(result.time_series[:, 0], float)

    open_line = record(500, 250, 250 - 28)
    for probe in (12, 68):
        assert (np.abs(record(80, 40, probe) / open_line - 1) < 1e-2).all()


def test_pole_extension_stability_lock():
    """Fast-lane canary for issue #636's fixture: the SHIPPED (statics-only)
    pad fill must decay on the high-Q edge-touching Lorentz slab.

    HISTORY / RE-BASELINE (2026-08-29, on b29f9de). The original #627b
    review measured, at 20,000 steps, last/mid-decile 649 for the
    pole-extended variant vs 0.1557 shipped, and at this test's 8,000
    steps 2.546 vs 0.4281 — so ratio < 1 at 8,000 steps then separated
    the variants and this test doubled as the physics-level guard against
    naive re-addition of pole-mask extension. Since c9c1864 (#655
    boundary-node fix) the instability ONSET HAS MOVED PAST 8,000 STEPS:
    re-measured on b29f9de, the pole-extended variant reads 0.4499 at
    8,000 steps (below 1 — this criterion no longer reds on naive
    re-addition) and 5.032 at 20,000 steps (still divergent), vs 0.2145
    shipped at 20,000 steps. The physics-level guard therefore lives in
    ``test_pole_extension_divergence_repro_636`` below (slow lane,
    20,000 steps, runs BOTH variants); the mask-level locks above red
    instantly on any naive re-addition in the fast lane.

    What this 8,000-step test still guards, cheaply: the shipped pad fill
    decaying on a resonant edge-touching interior — a ratio >= 1 here
    means the shipped extension has become unsafe for a resonant
    interior material.

    RE-BASELINE (2026-09-01, #808): the shipped rule now refuses the
    hi-face statics promotion for pole-carrying columns, so this
    fixture's x/y hi pads went from eps 4.0 to background and the
    measured envelope moved again: last/mid 0.4281 (pre-#655) -> 0.4499
    (b29f9de) -> 0.3979 (this change, x-hi pad eps=1.00 witnessed in the
    same run). Still decaying, as the #808 pre-declaration predicted —
    the gate only removes material from pads.
    The z-interior fixture gives the resonance real vacuum above and below it to couple through.
    """
    DX = 1e-3
    NA, NB, NZ = 45, 39, 12
    F0 = 3e9
    w0 = 2 * np.pi * F0
    STEPS = 8000

    sim = Simulation(freq_max=2.5 * F0, domain=(NA * DX, NB * DX, NZ * DX),
                      dx=DX, boundary="cpml", cpml_layers=8)
    sim.add_material("slab", eps_r=4.0,
                      lorentz_poles=[LorentzPole(omega_0=w0, delta=w0 / 120.0,
                                                  kappa=3.0 * w0 ** 2)])
    sim.add(Box((0.0, 0.0, 3 * DX), (NA * DX, NB * DX, 7 * DX)), material="slab")
    sim.add_source((NA * DX / 3, NB * DX / 3, 5.0 * DX), "ez",
                    waveform=GaussianPulse(f0=F0, bandwidth=0.8),
                    amplitude_kind="field")
    sim.add_probe(((NA - 3) * DX, NB * DX / 2, 5.0 * DX), "ez")

    grid = sim._build_grid()
    materials, debye_spec, lorentz_spec, pec_mask, *_ = sim._assemble_materials(grid)
    eps = np.asarray(materials.eps_r)
    plx, phx = grid.pad_x_lo, grid.pad_x_hi
    ply, plz = grid.pad_y_lo, grid.pad_z_lo
    pole_pad_hi = pole_pad_lo = None
    if lorentz_spec is not None:
        _, masks = lorentz_spec
        pole = np.asarray(masks[0])
        pole_pad_hi = int(pole[-phx:, :, :].sum())
        pole_pad_lo = int(pole[:plx, :, :].sum())
    pad_witness = (
        f"x-hi pad eps={float(eps[-phx, ply + 5, plz + 5]):.2f} "
        f"x-hi pad pole cells={pole_pad_hi} x-lo pad pole cells={pole_pad_lo}")

    assert pole_pad_hi == 0 and pole_pad_lo == 0, (
        f"pole cells reached a CPML pad ({pad_witness}) -- pole-mask "
        f"extension appears to have been reintroduced; see issue #636 "
        f"before touching this")

    result = sim.run(n_steps=STEPS, compute_s_params=False,
                      skip_preflight=True, subpixel_smoothing=False)
    ts = np.asarray(result.time_series, dtype=float).ravel()
    n = len(ts)
    deciles = [float(np.abs(ts[i * n // 10:(i + 1) * n // 10]).max())
               for i in range(10)]
    last, mid = deciles[-1], deciles[3]
    ratio = last / max(mid, 1e-300)

    print(f"\n#636 canary witness: last/mid={ratio:.4f} "
          f"deciles={[f'{d:.3e}' for d in deciles]} ({pad_witness})")

    assert np.isfinite(ts).all(), (
        f"non-finite field values ({pad_witness}) -- this fixture should "
        f"decay cleanly on shipped code")
    assert ratio < 1.0, (
        f"last-decile/mid-decile ratio {ratio:.4g} ({pad_witness}) -- the "
        f"shipped (statics-only) pad fill should have its last decile "
        f"below its mid-run decile on this high-Q edge-touching Lorentz "
        f"fixture (measured 0.3979 at this step count on the #808 change, "
        f"2026-09-01; 0.4281 in the original #636 discriminator; 0.1204 "
        f"at 20,000 steps on the #808 change). A ratio at or above 1 "
        f"means the shipped pad fill has become unsafe for a resonant "
        f"interior material -- see issues #636/#808 and "
        f"test_pole_extension_divergence_repro_636 before changing this "
        f"gate. deciles={deciles}")


class _PoleExtendedSim(Simulation):
    """Test-local harness for the #636 repro: replicate Lorentz/Debye pole
    masks into the CPML pads exactly the way the statics are replicated
    (including the #627a hi-face fallback), by piggybacking on
    ``extend_cpml_pad_materials`` with ``mask + 1`` as a fake eps array.
    This is the naive re-addition #627b tried and reverted; the shipped
    ``Simulation`` never does this. Mirrors
    the factorial 636 investigation.
    """

    def _assemble_materials(self, grid, **kw):
        """Without re-running the ungated statics extension, the harness would measure poles over vacuum epsilon instead of statics and poles both extended."""
        import jax.numpy as jnp
        from rfx.core.yee import MaterialArrays
        from rfx.geometry.rasterize_grid import extend_cpml_pad_materials

        out = super()._assemble_materials(grid, **kw)
        materials, debye_spec, lorentz_spec, *rest = out

        if kw.get("include_cpml_pad_extension", True):
            _e, _s, _m = extend_cpml_pad_materials(
                materials.eps_r, materials.sigma, materials.mu_r,
                grid.pad_x_lo, grid.pad_x_hi,
                grid.pad_y_lo, grid.pad_y_hi,
                grid.pad_z_lo, grid.pad_z_hi)
            materials = MaterialArrays(eps_r=_e, sigma=_s, mu_r=_m)

        def ext_masks(spec):
            if spec is None:
                return None
            poles, masks = spec
            plx, phx = grid.pad_x_lo, grid.pad_x_hi
            ply, phy = grid.pad_y_lo, grid.pad_y_hi
            plz, phz = grid.pad_z_lo, grid.pad_z_hi
            new_masks = []
            for m in masks:
                fake_eps = m.astype(jnp.float32) + 1.0
                z = jnp.zeros_like(fake_eps)
                o = jnp.ones_like(fake_eps)
                e, _, _ = extend_cpml_pad_materials(
                    fake_eps, z, o, plx, phx, ply, phy, plz, phz)
                new_masks.append(e > 1.5)
            return (poles, new_masks)

        return (materials, ext_masks(debye_spec), ext_masks(lorentz_spec),
                *rest)


@pytest.mark.slow
def test_pole_extension_divergence_repro_636():
    """Minimal committed repro AND physics-level lock for issue #636:
    extending dispersion-pole masks into the CPML pad turns a stable
    high-Q edge-touching Lorentz-slab simulation into a divergent one,
    while the shipped statics-only pad fill decays — same fixture, same
    harness, only the pole-pad contents differ.

    Re-baselined measurements (2026-09-01, on the #808 change, this exact
    fixture, 20,000 steps, last/mid-decile of |ez|):

      shipped (poles NOT extended)      : 0.1204   decays
      poles + statics extended into pad : 5.032    grows (finite, no NaN)

    The shipped number moved 0.2145 (b29f9de) -> 0.1204 because #808
    gates the hi-face statics promotion for pole-carrying columns (this
    fixture's hi pads are background now); the extended variant is
    UNCHANGED at 5.032 because ``_PoleExtendedSim`` re-extends the
    statics ungated, reproducing the documented b29f9de "statics+poles"
    state value-for-value — which is itself the witness that the harness
    still measures the same factorial row. The original #627b-era margins
    (0.1557 vs 649 at 20,000 steps; 0.4281 vs 2.546 at 8,000) are
    historical: since c9c1864 (#655) the onset sits past 8,000 steps,
    which is why this lock runs 20,000 steps in the slow lane and why
    ``test_pole_extension_stability_lock`` (8,000 steps) no longer
    separates the variants. Root-cause envelope and the measured
    factorial live in the archived investigation records.

    If the EXTENDED variant ever stops growing here, that is not noise:
    either the CPML/ADE composition changed (re-measure the #636 factorial
    before relying on it) or a deliberate fix landed — update this lock
    with the new measured margins in the same change.
    """
    DX = 1e-3
    NA, NB, NZ = 45, 39, 12
    F0 = 3e9
    w0 = 2 * np.pi * F0
    STEPS = 20000

    def build(cls):
        from rfx.geometry.csg import Box as _Box
        sim = cls(freq_max=2.5 * F0, domain=(NA * DX, NB * DX, NZ * DX),
                  dx=DX, boundary="cpml", cpml_layers=8)
        sim.add_material("slab", eps_r=4.0,
                         lorentz_poles=[LorentzPole(omega_0=w0,
                                                    delta=w0 / 120.0,
                                                    kappa=3.0 * w0 ** 2)])
        sim.add(_Box((0.0, 0.0, 3 * DX), (NA * DX, NB * DX, 7 * DX)),
                material="slab")
        sim.add_source((NA * DX / 3, NB * DX / 3, 5.0 * DX), "ez",
                       waveform=GaussianPulse(f0=F0, bandwidth=0.8),
                       amplitude_kind="field")
        sim.add_probe(((NA - 3) * DX, NB * DX / 2, 5.0 * DX), "ez")
        return sim

    def run_ratio(cls, expect_pad_poles):
        sim = build(cls)
        grid = sim._build_grid()
        _, _, lorentz_spec, *_ = sim._assemble_materials(grid)
        _, masks = lorentz_spec
        pole = np.asarray(masks[0])
        phx, plx = grid.pad_x_hi, grid.pad_x_lo
        n_pad = int(pole[:plx].sum() + pole[-phx:].sum())
        if expect_pad_poles:
            assert n_pad > 0, "harness failed to place poles in the pad"
        else:
            assert n_pad == 0, (
                f"shipped code put {n_pad} pole cells in the x pads -- "
                f"pole-mask extension appears to have been reintroduced")
        result = sim.run(n_steps=STEPS, compute_s_params=False,
                         skip_preflight=True, subpixel_smoothing=False)
        ts = np.asarray(result.time_series, dtype=float).ravel()
        assert np.isfinite(ts).all()
        n = len(ts)
        deciles = [float(np.abs(ts[i * n // 10:(i + 1) * n // 10]).max())
                   for i in range(10)]
        return deciles[-1] / max(deciles[3], 1e-300), deciles

    ratio_shipped, dec_s = run_ratio(Simulation, expect_pad_poles=False)
    ratio_extended, dec_e = run_ratio(_PoleExtendedSim, expect_pad_poles=True)

    print(f"\n#636 repro witness: shipped last/mid={ratio_shipped:.4g}, "
          f"extended last/mid={ratio_extended:.4g}")

    assert ratio_shipped < 1.0, (
        f"shipped variant no longer decays at 20,000 steps: last/mid = "
        f"{ratio_shipped:.4g} (measured 0.1204 on the #808 change, "
        f"2026-09-01; 0.2145 on b29f9de before the #808 gate); "
        f"deciles={dec_s}")
    assert ratio_extended > 1.0, (
        f"pole-extended variant no longer grows at 20,000 steps: last/mid "
        f"= {ratio_extended:.4g} (measured 5.032 on b29f9de). If a fix for "
        f"#636 landed deliberately, update this lock with new margins; "
        f"otherwise re-run the #636 factorial "
        f"(the archived investigation records) before trusting this. "
        f"deciles={dec_e}")
