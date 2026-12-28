"""A lumped element loads the E edge it sits on, and no other (#1236).

A port's load, an RLC resistor or capacitor is a device across ONE Yee edge:
an element declared on Ez at node n is a resistor (or capacitor) between node n
and node n + z. It is folded into the material as an equivalent conductivity or
permittivity at that node's cell, and until #1236 the fold carried no
component, so the E update added it to all three components at the node: a
50 ohm port on Ez was also a 50 ohm resistor on the Ex and Ey edges leaving the
node in +x and +y. On a centre-fed dipole that pinned the feed-tip radial field
on those two sides to 0.03 of the gap field against 0.37 on the free side, and
moved the resonance +0.34 % at lambda/43.

What is read here is the coefficient the solver multiplies each component by
(``e_component_coeffs``, the entry ``update_e`` uses) and the single-node
coefficient every port and source drive uses (``cell_component_e_coeffs``) --
not the stamp helper's own bookkeeping. The background is a random dielectric
and conductor, so the four-cell edge average is exercised around the stamp.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
import pytest

from rfx.core.yee import (
    MaterialArrays,
    cell_component_e_coeffs,
    cell_component_e_materials,
    component_e_materials,
    e_component_coeffs,
)
from rfx.sources.sources import stamp_lumped_eps, stamp_lumped_sigma

DT = 1.0e-12
DX = 1.0e-3
SHAPE = (6, 7, 8)
CELL = (2, 3, 4)
COMPONENTS = ("ex", "ey", "ez")


def _background():
    rng = np.random.default_rng(1236)
    eps = jnp.asarray(1.0 + 9.0 * rng.random(SHAPE).astype(np.float32))
    sigma = jnp.asarray(5.0 * rng.random(SHAPE).astype(np.float32))
    return MaterialArrays(eps, sigma, jnp.ones(SHAPE, jnp.float32))


def _coeffs(mats):
    ca, cb = e_component_coeffs(mats, DT, high_wall=(False, False, False))
    return [np.asarray(a) for a in ca], [np.asarray(b) for b in cb]


@pytest.mark.parametrize("kind", ["sigma", "eps"])
@pytest.mark.parametrize("component", COMPONENTS)
def test_a_stamp_changes_only_its_own_component_at_its_own_node(component,
                                                                  kind):
    """50 ohm (or 1 pF) on one edge: that edge's coefficient changes, at that
    node only; the other two components are bit-identical to no stamp.
    An earlier measurement of <= 1.3e-7 relative neighbour change versus element Cb changes to 0.86x (50 ohm) and 0.057x (1 pF) places the 1e-5 cutoff decades from both.
    """
    RESISTANCE_OHM = 50.0
    CAPACITANCE_F = 1e-12
    axis = COMPONENTS.index(component)
    base = _background()
    if kind == "sigma":
        value = 1.0 / (RESISTANCE_OHM * DX)
        mats = stamp_lumped_sigma(base, CELL, value, component)
    else:
        value = CAPACITANCE_F * DX / (8.8541878128e-12 * DX * DX)
        mats = stamp_lumped_eps(base, CELL, value, component)

    ca0, cb0 = _coeffs(base)
    ca1, cb1 = _coeffs(mats)
    for c in range(3):
        for name, a0, a1 in (("Ca", ca0[c], ca1[c]), ("Cb", cb0[c], cb1[c])):
            rel = np.abs(a1 - a0) / np.maximum(np.abs(a0), 1e-30)
            changed = np.argwhere(rel > 1e-5)
            if c == axis:
                assert [tuple(x) for x in changed] == [CELL], (
                    f"{COMPONENTS[c]} {name}: a stamp on {component} at {CELL} "
                    f"must change this component there and nowhere else; "
                    f"changed at {[tuple(x) for x in changed]}")
            else:
                assert changed.size == 0, (
                    f"{COMPONENTS[c]} {name} changed at "
                    f"{[tuple(x) for x in changed]}: a lumped element on "
                    f"{component} loads the {COMPONENTS[c]} edge too (#1236)")

    eps_c, sig_c = component_e_materials(mats, high_wall=(False, False, False))
    eps_b, sig_b = component_e_materials(base, high_wall=(False, False, False))
    got = (np.asarray(sig_c[axis])[CELL] - np.asarray(sig_b[axis])[CELL]
           if kind == "sigma" else
           np.asarray(eps_c[axis])[CELL] - np.asarray(eps_b[axis])[CELL])
    assert got == pytest.approx(value, rel=1e-5)

    for c, comp in enumerate(COMPONENTS):
        ca_n, cb_n = cell_component_e_coeffs(mats, CELL, comp, DT, high_wall=(False, False, False))
        assert float(ca_n) == pytest.approx(float(ca1[c][CELL]), rel=1e-6)
        assert float(cb_n) == pytest.approx(float(cb1[c][CELL]), rel=1e-6)


def test_two_elements_of_different_components_on_one_node_keep_both():
    """An Ez port and an Ex resistor + capacitor at the same node: each
    component carries its own element, Ey carries neither, and the cell
    keeps its volume."""
    base = _background()
    g_z = 1.0 / (50.0 * DX)
    g_x = 1.0 / (300.0 * DX)
    c_x = 3.0
    mats = stamp_lumped_sigma(base, CELL, g_z, "ez")
    mats = stamp_lumped_sigma(mats, CELL, g_x, "ex")
    mats = stamp_lumped_eps(mats, CELL, c_x, "ex")

    eps_c, sig_c = component_e_materials(mats, high_wall=(False, False, False))
    eps_b, sig_b = component_e_materials(base, high_wall=(False, False, False))
    d_sig = [float(np.asarray(s)[CELL] - np.asarray(b)[CELL])
             for s, b in zip(sig_c, sig_b)]
    d_eps = [float(np.asarray(e)[CELL] - np.asarray(b)[CELL])
             for e, b in zip(eps_c, eps_b)]
    assert d_sig == pytest.approx([g_x, 0.0, g_z], rel=1e-5, abs=1e-4)
    assert d_eps == pytest.approx([c_x, 0.0, 0.0], rel=1e-5, abs=1e-5)

    for comp, want_s, want_e in zip(COMPONENTS, (g_x, 0.0, g_z),
                                    (c_x, 0.0, 0.0)):
        e_n, s_n = cell_component_e_materials(mats, CELL, comp, high_wall=(False, False, False))
        e_0, s_0 = cell_component_e_materials(base, CELL, comp, high_wall=(False, False, False))
        assert float(s_n - s_0) == pytest.approx(want_s, rel=1e-5, abs=1e-4)
        assert float(e_n - e_0) == pytest.approx(want_e, rel=1e-5, abs=1e-5)

    assert np.array_equal(np.asarray(mats.sigma), np.asarray(base.sigma))
    sx, sy, sz = mats.sigma_lumped
    assert sy is None and sx is not None and sz is not None


def test_a_component_less_record_is_refused():
    """The pre-#1236 record (one array, no component) loaded all three edges.
    A caller still writing it must fail loudly, not keep that rule."""
    base = _background()
    bare = jnp.zeros(SHAPE, jnp.float32).at[CELL].add(20.0)
    mats = base._replace(sigma=base.sigma + bare, sigma_lumped=bare)
    with pytest.raises(TypeError, match="per E component"):
        component_e_materials(mats, high_wall=(False, False, False))
    with pytest.raises(TypeError, match="per E component"):
        cell_component_e_materials(mats, CELL, "ez", high_wall=(False, False, False))
    with pytest.raises(ValueError, match="one E edge"):
        stamp_lumped_sigma(base, CELL, 1.0, "hz")


def test_the_distributed_slab_update_loads_the_own_edge_only():
    """The multi-device E update, given the same record (#1303): two x slabs
    with the halo the runners stage. Each component's eps and sigma, built on
    each slab by ``slab_e_component_materials`` and gathered, are the
    single-device ``component_e_materials`` bit for bit, and the slab update
    ``_update_e_local`` on ``slab_e_coeffs`` then equals ``update_e`` to its
    own rounding. The
    random background exercises the four-cell mean; one element sits on Ez
    and one on Ey at the second slab's first real cell, whose i-1 cells are
    the first slab's.
    The two kernels spell the curl differently (division versus the jitted stencil), giving float32 rounding rather than a coefficient difference.
    """
    from rfx.core.yee import FDTDState
    from rfx.stepping.yee import update_e
    from rfx.runners._distributed_common import (
        _split_materials, _split_state, _update_e_local, slab_e_coeffs,
        slab_e_component_materials)

    n_dev, nx_per = 2, SHAPE[0] // 2
    seam = (nx_per, 3, 4)
    mats = stamp_lumped_sigma(_background(), seam, 1.0 / (50.0 * DX), "ez")
    mats = stamp_lumped_sigma(mats, seam, 1.0 / (300.0 * DX), "ey")
    rng = np.random.default_rng(7)
    h = [jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32))
         for _ in range(3)]
    z = jnp.zeros(SHAPE, jnp.float32)
    st = FDTDState(ex=z, ey=z, ez=z, hx=h[0], hy=h[1], hz=h[2],
                   step=jnp.array(0, jnp.int32))
    slab_mats = _split_materials(mats, n_dev)
    slab_st = _split_state(st, n_dev)
    fields = {c: [] for c in COMPONENTS}
    edge = {name: [[] for _ in COMPONENTS] for name in ("eps", "sigma")}
    for rank in range(n_dev):
        mat = MaterialArrays(
            slab_mats.eps_r[rank], slab_mats.sigma[rank], slab_mats.mu_r[rank],
            sigma_lumped=tuple(None if p is None else p[rank]
                               for p in slab_mats.sigma_lumped))
        local = FDTDState(*(getattr(slab_st, f)[rank] for f in
                            ("ex", "ey", "ez", "hx", "hy", "hz")),
                          step=jnp.array(0, jnp.int32))
        e_mats = slab_e_component_materials(mat, nx_per, SHAPE[0], rank=rank, high_wall=(False, False, False))
        for name, per_comp in zip(("eps", "sigma"), e_mats):
            for c, arr in enumerate(per_comp):
                edge[name][c].append(np.asarray(arr)[1:1 + nx_per])
        out = _update_e_local(local, slab_e_coeffs(mat, nx_per, SHAPE[0], DT, rank=rank, high_wall=(False, False, False)), DX)
        for c in COMPONENTS:
            fields[c].append(np.asarray(getattr(out, c))[1:1 + nx_per])
    for name, want in zip(("eps", "sigma"), component_e_materials(mats, high_wall=(False, False, False))):
        for c, comp in enumerate(COMPONENTS):
            got = np.concatenate(edge[name][c])
            assert got.tobytes() == np.asarray(want[c]).tobytes(), (name, comp)
    ref = update_e(st, mats, DT, DX, high_wall=(False, False, False))
    for comp in COMPONENTS:
        b = np.asarray(getattr(ref, comp))
        np.testing.assert_allclose(np.concatenate(fields[comp]), b, rtol=2e-6,
                                   atol=1e-6 * float(np.max(np.abs(b))),
                                   err_msg=comp)


def test_save_and_load_materials_keep_the_per_component_records(tmp_path):
    """A reloaded MaterialArrays must carry its lumped records per component:
    without them the port load is averaged over four cells (quartered)."""
    pytest.importorskip("h5py")
    from rfx.checkpoint import load_materials, save_materials
    mats = stamp_lumped_eps(stamp_lumped_sigma(_background(), CELL, 20.0, "ez"),
                            CELL, 3.0, "ex")
    save_materials(tmp_path / "m.h5", mats)
    back = load_materials(tmp_path / "m.h5")
    for name in ("sigma_lumped", "eps_r_lumped"):
        for a, b in zip(getattr(mats, name), getattr(back, name)):
            assert (a is None and b is None) or np.array_equal(np.asarray(a), np.asarray(b)), name
    for a, b in zip(component_e_materials(mats, high_wall=(False, False, False)), component_e_materials(back, high_wall=(False, False, False))):
        for x, y in zip(a, b):
            assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("stamp,value", [(stamp_lumped_eps, 1.1e9), (stamp_lumped_sigma, 1e8)])
@pytest.mark.parametrize("component", COMPONENTS)
def test_edges_beside_a_large_element_keep_every_bit(stamp, value, component):
    """1.1e9 is 1 uF and 1e8 S/m is 0.1 mOhm on a 0.1 mm cell. The spacing of
    float32 at either value is above the permittivity and the loss of the cell."""
    base = _background()
    own = COMPONENTS.index(component)
    bare = component_e_materials(base, high_wall=(False,) * 3)
    loaded = component_e_materials(stamp(base, CELL, value, component), high_wall=(False,) * 3)
    for before, after in zip(bare, loaded):
        for axis in range(3):
            before_c, after_c = np.asarray(before[axis]), np.array(after[axis])
            if axis == own:
                after_c[CELL] = before_c[CELL]
            assert np.array_equal(before_c, after_c), axis


@pytest.mark.parametrize("mesh", ["uniform", "graded"])
def test_a_decoupling_capacitor_leaves_the_run_finite(mesh):
    """1 uF on 0.1 mm cells in a closed box: float32 held no numbers after 437 steps."""
    import jax
    from rfx import GaussianPulse, Simulation

    def record(precision):
        dx = 1e-4
        profile = dict(dz_profile=np.r_[np.full(6, dx), np.full(6, 1.1 * dx)]) if mesh == "graded" else {}
        sim = Simulation(domain=(12 * dx, 12 * dx, 0 if profile else 12 * dx), dx=dx, freq_max=8e9,
                         boundary="pec", precision=precision, **profile)
        sim.add_lumped_rlc((6 * dx,) * 3, "ez", C=1e-6, topology="parallel")
        sim.add_source((4 * dx, 6 * dx, 6 * dx), "ez",
                       waveform=GaussianPulse(f0=6e10, bandwidth=.8), amplitude_kind="current")
        sim.add_probe((8 * dx, 6 * dx, 6 * dx), "ez")
        return np.asarray(sim.run(n_steps=1200, skip_preflight=True).time_series)[:, 0]

    single = record("float32")
    with jax.enable_x64():
        double = record("float64")
    assert np.max(np.abs(single - double)) <= 1e-4 * np.max(np.abs(double))


def test_a_file_that_holds_the_stamps_in_its_cells_still_loads(tmp_path):
    """Files up to 2.3.1 hold the sum of the volume and the stamps."""
    h5py = pytest.importorskip("h5py")
    from rfx.checkpoint import load_materials, save_materials
    mats = stamp_lumped_eps(stamp_lumped_sigma(_background(), CELL, 20.0, "ez"), CELL, 3.0, "ex")
    save_materials(tmp_path / "m.h5", mats)
    with h5py.File(tmp_path / "m.h5", "r+") as f:
        group = f["materials"]
        del group.attrs["stamps_in_cells"]
        group["eps_r"][CELL] += 3.0
        group["sigma"][CELL] += 20.0
    back = load_materials(tmp_path / "m.h5")
    np.testing.assert_allclose(back.eps_r, mats.eps_r, rtol=1e-6)
    np.testing.assert_allclose(back.sigma, mats.sigma, atol=2e-6)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("capacitance", [0.0, 1e-10])
def test_a_capacitor_does_not_hide_an_unstable_pole(capacitance, graded):
    """An override lowers the permittivity of a Lorentz cell. The other edges of the
    capacitor's cell read that value, so the run is refused as without the capacitor."""
    from rfx import Box, GaussianPulse, Simulation
    from rfx.materials.lorentz import LorentzPole
    dx = 1e-3
    profile = dict(dz_profile=np.full(12, dx)) if graded else {}
    sim = Simulation(domain=(.012, .012, 0 if graded else .012), dx=dx, freq_max=10e9, boundary="pec", **profile)
    sim.add_material("resonant", eps_r=20., lorentz_poles=[LorentzPole(2 * np.pi * 5e9, 1e9, 3e24)])
    sim.add(Box((.006,) * 3, (.007,) * 3), material="resonant")
    if capacitance:
        sim.add_lumped_rlc((.006,) * 3, "ez", C=capacitance, topology="parallel")
    sim.add_source((.004, .006, .006), "ez", waveform=GaussianPulse(5e9, .8), amplitude_kind="current")
    sim.add_probe((.008, .006, .006), "ez")
    with pytest.raises(ValueError, match="Lorentz/Drude poles"):
        sim.forward(n_steps=2, skip_preflight=True, eps_override=jnp.ones(sim._build_realized_grid().shape))
