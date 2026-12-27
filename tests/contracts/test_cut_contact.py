"""Dielectric contact against an exact height-independent cavity mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.model.contact_cells import extend_to_contact

C = 299792458.


def filled(d, er, *, domain_wall=False, over=0., h=.001, smoothing=False):
    p = round(.024/h)
    top = d*h
    bc = BoundarySpec(x="pec", y="pec", z=Boundary("pec", "pec", conformal=domain_wall))
    s = Simulation(domain=(.024,.024,top if domain_wall else (int(d)+7)*h),
                   dx=h, boundary=bc, freq_max=8e9, snap="strict" if d > 40 else "declared")
    s.add_material("fill", eps_r=er)
    s.add(Box((0.,0.,0.), (.024,.024,top+over*h)), material="fill")
    if not domain_wall:
        s.add(Box((-2*h,-2*h,top), (.024+2*h,.024+2*h,(int(d)+8)*h)), material="pec")
    dt = float(s.freeze_mesh().dt)
    arg = np.sqrt(2/er)*(C*dt/h)*np.sin(np.pi/(2*p))
    exact = np.arcsin(arg)/(np.pi*dt)
    s.add_source((.012,.012,2*h), "ez", amplitude_kind="current",
                 waveform=GaussianPulse(f0=exact, bandwidth=.22, amplitude=1.e-6))
    s.add_probe((.012,.012,2*h), "ez")
    r = s.run(n_steps=12000, conformal_pec=True, subpixel_smoothing=smoothing)
    y = np.asarray(r.time_series, float)[:, 0]
    return y, dt, exact


@pytest.mark.parametrize("d,er", [(6.2,4.), (6.4,4.), (6.4,10.), (40.35,4.), (40.35,10.)])
@pytest.mark.parametrize("domain_wall", [False, True])
def test_contact_supports_the_filled_mode(d, er, domain_wall):
    y, dt, exact = filled(d, er, domain_wall=domain_wall)
    assert np.isfinite(y).all()
    next_mode = np.sqrt(1 + .5*(24/d)**2)
    top = min(1.30, (1 + next_mode)/2)
    for stop in (9000,10500,12000):
        v = y[3000:stop]
        v = (v-v.mean())*np.hanning(v.size)
        t = dt*np.arange(v.size)
        def amplitude(f):
            return abs(v @ np.exp(-2j*np.pi*f*t))
        fs = exact*np.linspace(.95,top,141)
        a = np.array([amplitude(f) for f in fs])
        i = int(a.argmax())
        assert 0 < i < len(fs)-1 and a[i] > 0.
        lo, hi = fs[i-1], fs[i+1]
        for _ in range(14):
            x, z = (2*lo+hi)/3, (lo+2*hi)/3
            if amplitude(x) < amplitude(z):
                lo = x
            else:
                hi = z
        assert abs((lo+hi)/(2*exact)-1) < .001


@pytest.mark.parametrize("h", [.001, .00075, .0005])
def test_drawn_contact_matches_overdraw_but_air_gap_survives(h):
    contact, extended, gap = (filled(6.4, 4., h=h, over=over)[0][3000:] for over in (0., 1., -.4))
    scale = np.linalg.norm(extended)
    assert np.linalg.norm(contact-extended) < 1.e-4*scale
    assert np.linalg.norm(gap-contact) > .01*scale


def _record(fill, lid, periodic=False):
    h = .001
    s = Simulation(domain=(.024, .024, .013), dx=h, freq_max=8e9, snap="declared",
                   boundary=BoundarySpec(x="periodic" if periodic else "pec", y="pec", z="pec"))
    s.add_material("fill", eps_r=4., sigma=.02)
    for name, boxes in (("fill", fill), ("pec", lid)):
        for lo, hi in boxes:
            s.add(Box(tuple(v*h for v in lo), tuple(v*h for v in hi)), material=name)
    s.add_source((.012, .012, 2*h), "ez", amplitude_kind="current",
                 waveform=GaussianPulse(f0=5e9, bandwidth=.8, amplitude=1.e-6))
    for p in ((5, 7, 6), (12, 12, 6), (19, 9, 3)):
        s.add_probe(tuple(v*h for v in p), "ez")
    return np.asarray(s.run(n_steps=200, conformal_pec=True, skip_preflight=True).time_series)


def test_a_contact_does_not_depend_on_how_its_bodies_are_drawn():
    fill, lid = [((0, 0, 0), (24, 24, 6.4))], [((-2, -2, 6.4), (26, 26, 14))]
    whole = _record(fill, lid)
    peak = abs(whole).max()
    assert abs(_record([((0, 0, 0), (24, 24, 6))], lid) - whole).max() > .1*peak
    for pieces, metal in (
        (fill, [((-2, -2, 6.4), (12.5, 26, 14)), ((12.5, -2, 6.4), (26, 26, 14))]),
        (fill, [((-2, -2, 6.4), (26, 26, 8)), ((-2, -2, 8), (26, 26, 14))]),
        ([((0, 0, 0), (12.5, 24, 6.4)), ((12.5, 0, 0), (24, 24, 6.4))], lid),
        ([((0, 0, 0), (24, 24, 3.5)), ((0, 0, 3.5), (24, 24, 7.4))], lid),
    ):
        np.testing.assert_allclose(_record(pieces, metal), whole, rtol=0, atol=1e-6*peak)


def test_a_contact_follows_its_bodies_through_a_period():
    whole = _record([((0, 0, 0), (24, 24, 6.4))], [((0, -2, 6.4), (24, 26, 14))], True)
    for a, b in ((24, 48), (6, 30), (-30, -6)):
        moved = _record([((a, 0, 0), (b, 24, 6.4))], [((a, -2, 6.4), (b, 26, 14))], True)
        np.testing.assert_allclose(moved, whole, rtol=0, atol=1e-6*abs(whole).max())


@pytest.mark.parametrize("extra", ["none", "same box again", "box inside", "cylinder first", "cylinder last"])
def test_a_contact_keeps_its_medium_beside_redundant_shapes(extra):
    from rfx import Cylinder
    fill = Box((0., 0., 0.), (.012, .012, .0064))
    rod = Cylinder((.003, .003, .0032), .0028, .0064, "z")
    bodies = {"none": [fill], "same box again": [fill, fill], "box inside": [fill, Box((0., 0., .003), (.006, .006, .006))],
              "cylinder first": [rod, fill], "cylinder last": [fill, rod]}
    whole = _small_cavity(bodies["none"]).forward(n_steps=60, skip_preflight=True).time_series
    drawn = _small_cavity(bodies[extra]).forward(n_steps=60, skip_preflight=True).time_series
    assert abs(np.asarray(whole)).max() > 0.
    np.testing.assert_array_equal(drawn, whole)


def test_another_medium_in_the_free_part_keeps_the_cell():
    fill = Box((0., 0., 0.), (.012, .012, .0064))
    air = Box((0., 0., .0061), (.012, .012, .0073))
    bare = Box((0., 0., 0.), (.012, .012, .006))
    drawn = _small_cavity([fill], air).forward(n_steps=60, skip_preflight=True).time_series
    np.testing.assert_array_equal(drawn, _small_cavity([bare]).forward(n_steps=60, skip_preflight=True).time_series)


def test_a_whole_grid_override_is_the_permittivity_of_the_contact_too():
    def passed(value, bodies):
        sim = _small_cavity(bodies)
        eps = jnp.full(sim._build_grid().shape, 4.).at[:, :, 6].set(value)
        return sim.forward(n_steps=10, eps_override=eps, skip_preflight=True).time_series

    def jvp(bodies):
        return jax.jit(lambda v: jax.jvp(lambda x: passed(x, bodies), (v,), (jnp.ones_like(v),)))(jnp.float32(9.))

    empty, filled = jvp([]), jvp([Box((0., 0., 0.), (.012, .012, .0064))])
    assert abs(np.asarray(filled[1])).max() > 0.
    for a, b in zip(empty, filled):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["eps", "sigma", "mu_r"])
def test_an_override_of_one_value_leaves_the_others_in_the_absorber(name):
    """The contact row holds eps 1, mu 3 and 0.2 S/m. One of them given again, or moved by one rounding, changes nothing."""
    declared = dict(eps_r=1., sigma=.2, mu_r=3.)
    sim = Simulation(domain=(.016, .012, .012), dx=.001, freq_max=12e9, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="pec", z=Boundary("pec", "pec", conformal=True)))
    sim.add_material("fill", **declared)
    sim.add(Box((0., -.002, -.002), (.016, .014, .014)), material="fill")
    sim.add(Box((0., -.002, .0064), (.016, .014, .014)), material="pec")
    sim.add_source((.015, .006, .005), "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
    sim.add_probe((.015, .006, .006), "ez")
    value = declared[name if name != "eps" else "eps_r"]
    plain = np.asarray(sim.forward(n_steps=40, skip_preflight=True).time_series)
    for given in (value, value * (1 + 2.**-23)):
        cells = jnp.full(sim._build_grid().shape, given, dtype=jnp.float32)
        record = sim.forward(n_steps=40, skip_preflight=True, **{name + "_override": cells}).time_series
        np.testing.assert_allclose(record, plain, atol=1e-6 * abs(plain).max(), rtol=0)


@pytest.mark.parametrize("kind", [np.float32, float])
def test_a_metal_face_at_a_cell_centre_reads_the_dielectric_in_either_precision(kind):
    """The single-precision face stands 1.2 nm above the centre, less than the band in which a centre lies on a face."""
    face = kind(35.5e-3)
    sim = Simulation(domain=(.012, .012, .040), dx=.001, freq_max=8e9, snap="declared",
                     boundary=BoundarySpec(x=Boundary("pec", "pec", conformal=True), y="pec", z="pec"))
    sim.add_material("fill", eps_r=4.)
    sim.add(Box((0., 0., 0.), (.012, .012, face)), material="fill")
    sim.add(Box((-.002, -.002, face), (.014, .014, .042)), material="pec")
    grid = sim._build_grid()
    materials, *_, shapes, _, _ = sim._assemble_materials(grid)
    np.testing.assert_array_equal(np.asarray(extend_to_contact(materials, grid, sim, shapes).eps_r)[:12, :12, 35], 4.)


def _contact(boxes, domain, walls, axes=((), "y")):
    """The permittivity of the cells once the contacts are complete; ``walls`` of x."""
    conformal = [Boundary("pec", "pec", conformal=True) if a in axes[1] else "pec" for a in "yz"]
    sim = Simulation(domain=domain, dx=.001, freq_max=8e9, snap="declared",
                     boundary=BoundarySpec(x=walls, y=conformal[0], z=conformal[1]))
    sim.add_material("fill", eps_r=4.)
    for lo, hi, name in boxes:
        sim.add(Box(lo, hi), material=name)
    grid = sim._build_grid()
    materials, *_, shapes, _, _ = sim._assemble_materials(grid)
    return np.asarray(extend_to_contact(materials, grid, sim, shapes).eps_r)


def test_the_width_of_the_domain_does_not_decide_which_medium_a_cell_holds():
    """The centre of the cell stands 40 nm below the lid, in the gap drawn under it, however far the side wall is."""
    boxes = [((-.002, -.002, 0.), (.05, .012, .00335), "fill"), ((-.002, -.002, .00350004), (.05, .012, .012), "pec")]
    for width in (.010, .040):
        np.testing.assert_array_equal(_contact(boxes, (width, .010, .010), "pec")[:10, :10, 3], 1.)


@pytest.mark.parametrize("kind", [float, np.float32])
@pytest.mark.parametrize("start", [0., .00504, .0083])
def test_a_lid_all_the_way_round_a_period_may_start_anywhere(start, kind):
    boxes = [((0., -.002, 0.), (.012, .014, .0064), "fill"),
             ((kind(start), -.002, .0064), (kind(start + .012), .014, .014), "pec")]
    np.testing.assert_array_equal(_contact(boxes, (.012,)*3, "periodic")[:12, :12, 6], 4.)


def _small_cavity(fill, air=None):
    sim = Simulation(domain=(.012,)*3, dx=.001, freq_max=8e9, snap="declared",
                     boundary=BoundarySpec(x=Boundary("pec", "pec", conformal=True), y="pec", z="pec"))
    sim.add_material("fill", eps_r=4.)
    sim.add_material("gas", eps_r=1.)
    for body in fill:
        sim.add(body, material="fill")
    if air is not None:
        sim.add(air, material="gas")
    sim.add(Box((-.002, -.002, .0064), (.014, .014, .014)), material="pec")
    sim.add_source((.006, .006, .005), "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
    for k in (5, 6):
        sim.add_probe((.006, .006, k*.001), "ez")
    return sim


@pytest.mark.parametrize("held", [None, 4.2])
@pytest.mark.parametrize("order", [1, -1])
def test_two_names_of_one_traced_medium_fill_the_contact_like_one(order, held):
    """The second name redraws the cell below the contact and leaves the contact to the first.

    With ``held`` the first name keeps that Python number, whose float32 value the fields read.
    """
    base = held or 4.

    def field(value, names):
        sim = _small_cavity([])
        fill = Box((0., 0., 0.), (.012, .012, .0064)), Box((0., 0., .003), (.012, .012, .006))
        for name, body in list(zip(("first", "second")[:names], fill))[::order]:
            sim.add_material(name, eps_r=held if held and name == "first" else value)
            sim.add(body, material=name)
        return sim.forward(n_steps=10, skip_preflight=True).time_series[:, 1]

    one, two = (lambda value, n=n: field(value, n) for n in (1, 2))
    whole, slope = jax.jvp(one, (base,), (1.,))
    peak = np.abs(np.asarray(whole)).max()
    for drawn in (two(base), two(jnp.float32(base)), jax.jit(two)(base)):
        np.testing.assert_allclose(drawn, whole, rtol=0, atol=1e-6 * peak)
    if held is None:
        np.testing.assert_allclose(jax.jvp(two, (base,), (1.,))[1], slope, rtol=0, atol=1e-5 * np.abs(slope).max())


def test_a_wall_that_covers_both_periodic_axes_has_one_image():
    from types import SimpleNamespace
    from rfx.model.contact_cells import _images
    grid = SimpleNamespace(periodic_axes="xy", domain=(.006, .006, .0246))
    assert len(_images(((-2.46, -2.46, .0246), (2.466, 2.466, 2.5)), grid)) == 1
    assert len(_images(((-.001, 0., 0.), (.002, .006, .01)), grid)) == 2


@pytest.mark.parametrize("wall", ["pec", "periodic"])
@pytest.mark.parametrize("gap", [0., 2.4e-8, 4.4e-8])
def test_a_slot_in_a_lid_does_not_depend_on_cuts_of_the_metal_elsewhere(gap, wall):
    """The slot ends at y = 3 mm; the lid beyond is one Box, or two that meet in the plane of the slot."""
    def medium(*far):
        s = Simulation(domain=(.012,)*3, dx=.001, freq_max=8e9, snap="declared", boundary=BoundarySpec(
            x=wall, y=Boundary("pec", "pec", conformal=True), z="pec"))
        s.add_material("board", eps_r=4.)
        s.add(Box((0., -.002, 0.), (.012, .014, .0064)), material="board")
        for x0, x1, y0, y1 in ((0., .00825 - gap/2, .003, .014), (.00825 + gap/2, .012, .003, .014), *far):
            s.add(Box((x0, y0, .0064), (x1, y1, .014)), material="pec")
        g = s._build_grid()
        m, *_, shapes, _, _ = s._assemble_materials(g)
        return np.asarray(extend_to_contact(m, g, s, shapes).eps_r)[:, :, 6]

    whole = medium((0., .012, -.002, .003))
    assert whole[8, 8] == (1. if gap else 4.) and whole[7, 8] == whole[9, 8] == whole[8, 1] == 4.
    np.testing.assert_array_equal(medium((0., .00825, -.002, .003), (.00825, .012, -.002, .003)), whole)


@pytest.mark.parametrize("seed", range(12))
def test_a_contact_cell_holds_the_medium_at_the_centre_of_its_free_part(seed):
    """Random boxes of two media and metal on tenths of a cell, against samples at the centres of those tenths."""
    from rfx.model.conductors import assembled_materials, solve_conductors

    n, parts, rng = 6, 10, np.random.default_rng(seed)
    s = Simulation(domain=(n*1e-3,)*3, dx=1e-3, freq_max=5e9, snap="declared",
                   boundary=BoundarySpec(x="periodic" if seed % 3 == 0 else "pec", y="pec", z="pec"))

    def interval(share):
        while rng.random() < share:
            lo, hi = sorted(rng.integers(0, n*parts + 1, 2))
            if hi - lo > parts:
                return int(lo), int(hi)
        return 0, n*parts

    drawn = [(name, [interval(share) for _ in range(3)])
             for name, share in (("one", .4), ("two", .7), ("pec", .9), ("pec", .9))]
    drawn.append(("pec", [(0, n*parts), (0, n*parts), (int(rng.integers(31, 36)), n*parts)]))
    for number, name in enumerate(("one", "two")):
        s.add_material(name, eps_r=2. + number, sigma=.01*(1 + number))
    solid, media = np.zeros((n*parts,)*3, dtype=bool), []
    for name, box in drawn:
        s.add(Box(*(tuple(end[i]*1e-3/parts for end in box) for i in (0, 1))), material=name)
        if name == "pec":
            solid[tuple(slice(*end) for end in box)] = True
        else:
            media.append((2. + (name == "two"), box))
    grid = s._build_grid()
    got = assembled_materials(solve_conductors(s, grid, realization_options=(False, True)))
    completed = extend_to_contact(got[0], grid, s, got[4])
    want, cells = np.asarray(got[0].eps_r).copy(), 0
    for cell in np.ndindex((n,)*3):
        block, at, cut = solid[tuple(slice(c*parts, (c + 1)*parts) for c in cell)], [], False
        for a in range(3):
            free = np.flatnonzero(~block.all(axis=tuple(b for b in range(3) if b != a)))
            if not free.size:
                break
            lo, hi = free[0], free[-1] + 1
            inside = lo >= parts/2 or hi <= parts/2
            cut |= inside
            at.append(cell[a]*parts + ((lo + hi)/2 if inside else parts/2))
        if cut and len(at) == 3:
            cells += 1
            want[cell] = next((value for value, box in reversed(media)
                               if all(lo <= x < hi for x, (lo, hi) in zip(at, box))), 1.)
    assert cells
    np.testing.assert_array_equal(np.asarray(completed.eps_r)[:n, :n, :n], want[:n, :n, :n])
    np.testing.assert_allclose(np.asarray(completed.sigma)[:n, :n, :n], .01*(want[:n, :n, :n] - 1.), rtol=1e-6)


@pytest.mark.parametrize("lid", ["wall", "box to the domain", "box through the absorbers"])
def test_a_contact_continues_into_the_absorbers(lid):
    """A filled guide drawn to its declared length and one drawn through both absorbers are the same guide."""
    wall = lid == "wall"

    def field(reach):
        sim = Simulation(domain=(.016, .012, .0064 if wall else .012), dx=.001, freq_max=12e9, cpml_layers=8,
                         snap="declared", boundary=BoundarySpec(x="cpml", y=Boundary("pec", "pec", conformal=not wall),
                                                                z=Boundary("pec", "pec", conformal=wall)))
        sim.add_material("fill", eps_r=4., mu_r=1.5)
        sim.add(Box((-reach, 0., 0.), (.016 + reach, .012, .0064)), material="fill")
        if not wall:
            over = .02 if lid.endswith("absorbers") else 0.
            sim.add(Box((-over, -.002, .0064), (.016 + over, .014, .014)), material="pec")
        sim.add_source((.002, .006, .005), "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        for x in (.001, .008, .015):
            sim.add_probe((x, .006, .006), "ez")
        return np.asarray(sim.forward(n_steps=64, skip_preflight=True).time_series)

    drawn, through = field(0.), field(.010)
    assert abs(through).max() > 0.
    np.testing.assert_array_equal(drawn, through)


@pytest.mark.parametrize("body", ["cylinder", "sphere"])
def test_a_traced_surface_at_the_centre_of_a_free_part_reads_like_a_plain_one(body):
    """The bodies end 6.2 mm high, the centre of the 0.4 mm that a lid leaves of the cell, up to float32 rounding."""
    from rfx import Cylinder, Sphere

    def field(height):
        shape = (Cylinder((.006, .006, height), .003, .0056) if body == "cylinder" else
                 Sphere((.0065, .0065, height), .0028))
        return _small_cavity([shape]).forward(n_steps=10, skip_preflight=True).time_series[:, 1]

    height = jnp.float32(.0034)
    plain = np.asarray(field(float(height)))
    for other in (field(height), jax.jit(field)(height), jax.vmap(field)(jnp.array([height, .004]))[0]):
        np.testing.assert_allclose(other, plain, rtol=0, atol=1e-6*abs(plain).max())


def test_a_design_variable_below_a_contact_does_not_reach_into_it():
    """The layer below the contact differs from the fixed medium in the eighth digit, which float64 holds."""
    def sample(value, cells):
        sim = Simulation(domain=(.012,)*3, dx=.001, freq_max=8e9, snap="declared", precision="float64",
                         boundary=BoundarySpec(x=Boundary("pec", "pec", conformal=True), y="pec", z="pec"))
        sim.add_material("fixed", eps_r=4.2)
        sim.add_material("variable", eps_r=value)
        sim.add(Box((0., 0., 0.), (.012, .012, .007)), material="fixed")
        sim.add(Box((0., 0., .002), (.012, .012, .0058)), material="variable")
        sim.add(Box((-.002, -.002, .0064), (.014, .014, .014)), material="pec")
        sim.add_source((.006, .006, .005), "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.006, .006, .006), "ez")
        eps = (jnp.ones(sim._build_grid().shape).at[:12, :12, :7].set(4.2).at[:12, :12, 2:6].set(value)
               if cells else None)
        return sim.forward(n_steps=5, eps_override=eps, skip_preflight=True).time_series[2, 0]

    with jax.enable_x64():
        for value in (4.1999999, 4.2):
            (a, da), (b, db) = (jax.jvp(lambda v: sample(v, cells), (value,), (1.,)) for cells in (False, True))
            assert db != 0.
            np.testing.assert_allclose((a, da), (b, db), rtol=1e-9)
