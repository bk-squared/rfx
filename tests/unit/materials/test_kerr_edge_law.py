"""The Kerr law on each E edge: one law for all that the edge holds, with one energy.

A wall, a material surface and a closed form give the expected value; no result is compared with an earlier one.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.yee import EPS_0, MU_0, MaterialArrays, init_state
from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.grid import Grid
from rfx.materials.debye import DebyePole
from rfx.simulation import SourceSpec, run
from rfx.stepping.kerr import edge_index, kerr_step
from tests._x64_compat import enable_x64

C0, H = 299792458.0, 1e-3
XYZ = "xyz"


@pytest.fixture
def x64():
    with enable_x64():
        yield


def _medium(domain, walls, eps_r, chi3):
    """Double precision: over a record, single-precision rounding alone parts two equal fields by 10 to 20 steps."""
    sim = Simulation(freq_max=16e9, domain=domain, dx=H, boundary=BoundarySpec(**dict(zip(XYZ, walls))),
                     cpml_layers=0, precision="float64")
    sim.add_material("medium", eps_r=eps_r, chi3=chi3)
    sim.add(Box((0.0,) * 3, domain), material="medium")
    return sim


@pytest.mark.parametrize("entry", ("run", "forward"))
@pytest.mark.parametrize("axis", range(3))
def test_both_magnetic_walls_of_a_kerr_line_reflect_alike(axis, entry, x64):
    """The pulse from the middle reaches both walls and comes back; no source touches a wall."""
    along, field = np.eye(3)[axis], "e" + XYZ[(axis + 1) % 3]
    walls = ["periodic"] * 3
    walls[axis] = "pmc"
    records = []
    for chi3 in (4e-6, 0.0):
        sim = _medium(tuple(0.040 * along + 0.003 * (1 - along)), walls, 2.0, chi3)
        sides = [np.eye(3)[a] for a in range(3) if a != axis]
        for j, k in np.ndindex(3, 3):
            sim.add_source(tuple(0.020 * along + H * (j * sides[0] + k * sides[1])), field, amplitude_kind="current",
                           waveform=GaussianPulse(f0=8e9, bandwidth=0.9, amplitude=1e-6))
        for place in (0.010, 0.030, 0.0, 0.040):
            sim.add_probe(tuple(place * along), field)
        records.append(np.asarray(getattr(sim, entry)(n_steps=330, skip_preflight=True).time_series, float))
    got, linear = records
    peak = np.abs(got).max()
    assert np.abs(got - linear).max() > 1e-2 * peak
    np.testing.assert_allclose(got[:, 0::2], got[:, 1::2], rtol=0, atol=1e-12 * peak)


def test_a_point_source_sends_the_same_field_to_both_sides_of_a_uniform_medium(x64):
    """An Ez edge lies in the planes x and y that mirror the medium onto itself, and x and y are alike."""
    sim = _medium((12 * H,) * 3, ("periodic",) * 3, 2.25, 1.0)
    centre = np.full(3, 6 * H)
    sim.add_source(tuple(centre), "ez", waveform=GaussianPulse(f0=8e9, bandwidth=0.6), amplitude_kind="field")
    for step in ((3, 0, 0), (-3, 0, 0), (0, 3, 0), (0, -3, 0)):
        sim.add_probe(tuple(centre + np.array(step) * H), "ez")
    sides = np.asarray(sim.run(n_steps=80, skip_preflight=True).time_series)
    np.testing.assert_allclose(sides, sides[:, :1] * np.ones(4), rtol=0, atol=1e-10 * np.abs(sides).max())


def _tone(series, dt, f0, periods):
    k = np.arange(len(series) - round(periods / f0 / dt), len(series))
    w = 2 * np.pi * f0 * dt
    basis = np.stack([f(m * w * k) for m in (1, 3) for f in (np.cos, np.sin)] + [np.ones(len(k))], 1)
    a = np.linalg.lstsq(basis, series[k], rcond=None)[0]
    return complex(a[0], a[1])


def _slab_transmission(h, chi3, slab=True):
    f0 = 5e9
    sim = Simulation(freq_max=10e9, domain=(0.12, 4 * h, 3 * h), dx=h, boundary="cpml", cpml_layers=16)
    if slab:
        sim.add_material("medium", eps_r=2.25, chi3=chi3)
        sim.add(Box((0.05, -1, -1), (0.06, 1, 1)), material="medium")
    sim.add_tfsf_source(f0=f0, amplitude=1.0, polarization="ez", direction="+x", waveform="continuous_wave")
    sim.add_probe((0.09, 2 * h, h), component="ez")
    dt = float(sim._build_grid().dt)
    series = np.asarray(sim.run(n_steps=round(30 / f0 / dt), skip_preflight=True).time_series, float)[:, 0]
    return _tone(series, dt, f0, 8)


def _first_order_slab_phase():
    """Phase per chi3 of a unit wave through the slab: the overlap of its linear field with itself, sent both ways."""
    n, d, k0 = 1.5, 0.01, 2 * np.pi * 5e9 / C0
    e = np.exp(1j * n * k0 * d)
    inside = np.linalg.solve([[e, 1 / e], [n * e, -n / e]], np.array([1, 1], complex))
    incident = (inside.sum() + n * (inside[0] - inside[1])) / 2
    a, b = inside / incident
    x = (np.arange(4000) + 0.5) * d / 4000
    e1, e2 = (a * np.exp(1j * n * k0 * s) + b * np.exp(-1j * n * k0 * s) for s in (x, d - x))
    return float(np.imag(0.5j * k0 * np.sum(0.75 * np.abs(e1) ** 2 * e1 * e2) * d / 4000 * incident))


@pytest.mark.slow
def test_the_phase_that_a_kerr_slab_adds_meets_first_order_theory_and_converges():
    """Both surfaces hold half of each material; the law must take the share that the edge has."""
    errors = []
    for h in (2e-3, 1e-3):
        amplitude, base = abs(_slab_transmission(h, 0.0, slab=False)), _slab_transmission(h, 0.0)
        weak, strong = (np.angle(_slab_transmission(h, chi3) / base) / (chi3 * amplitude ** 2) for chi3 in (0.01, 0.02))
        errors.append((2 * weak - strong) / _first_order_slab_phase() - 1)
    assert abs(errors[0]) < 0.04 and abs(errors[1]) < 0.01


def _line_phase(plate, chi3):
    """Phase of a wave between two probes 84 mm apart on a parallel-plate line whose upper plate is at ``plate``.

    The record stops before an echo of either end returns.
    """
    f0, eps_r = 5e9, 2.0
    sim = Simulation(freq_max=10e9, domain=(0.6, 2 * H, plate), dx=H, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="periodic", z=Boundary("pec", "pec", conformal=True)))
    sim.add_material("medium", eps_r=eps_r, chi3=chi3)
    sim.add(Box((-1, -1, -1), (1, 1, 1)), material="medium")
    grid = sim._build_grid()
    for j in range(grid.shape[1]):
        for k in range(int(np.ceil(plate / H - 1e-9))):
            sim.add_source((0.25, j * H, k * H), "ez", amplitude_kind="current",
                           waveform=lambda t: 1.5e-8 * jnp.sin(2 * jnp.pi * f0 * t) * (1 - jnp.exp(-(t * f0 / 2) ** 2)))
    for x in (0.26, 0.344):
        sim.add_probe((x, 0.0, 0.0), "ez")
    dt = float(grid.dt)
    series = np.asarray(sim.run(n_steps=round(2.4e-9 / dt), skip_preflight=True).time_series, float)
    first, second = (_tone(series[:, i], dt, f0, 4) for i in (0, 1))
    return np.angle(second / first), abs(first)


@pytest.mark.slow
@pytest.mark.parametrize("plate", (3 * H, 3.5 * H))
def test_a_plate_that_cuts_the_kerr_edges_leaves_the_phase_of_the_wave(plate):
    """A plane wave between plates knows nothing of their distance: 3 chi3 E^2 / (8 eps_r) of its phase is added."""
    base, field = _line_phase(plate, 0.0)
    chi3 = 0.02 * 2.0 / (3 * field ** 2)
    bent, level = _line_phase(plate, chi3)
    added = np.angle(np.exp(1j * (bent - base)))
    wanted = 2 * np.pi * 5e9 / C0 * np.sqrt(2.0) * 0.084 * 3 * chi3 * level ** 2 / 16
    assert abs(added) == pytest.approx(wanted, rel=0.02)


@pytest.mark.parametrize("closed", (False, True))
def test_the_nonlinear_displacement_is_the_derivative_of_one_energy(closed):
    """dD_i/dE_j = dD_j/dE_i, each edge taken with its share of the volume. Without that a box with no loss gains or
    loses energy at every step."""
    shape, rng = (5, 6, 4), np.random.default_rng(3)
    volume = []
    for along in range(3):
        rows = [np.ones(n) for n in shape]
        if closed:
            for t in range(3):
                rows[t][-1] = 0.0 if t == along else 0.5
                rows[t][0] = 1.0 if t == along else 0.5
        volume.append(np.einsum("i,j,k->ijk", *rows))
    with enable_x64():
        chi3 = jnp.asarray(rng.random(shape))
        field, one, other = (tuple(jnp.asarray(rng.normal(size=shape)) for _ in range(3)) for _ in range(3))

        def displacement(e):
            share = edge_index(e, chi3, (1.0,) * 3, periodic=(not closed,) * 3, high_wall=(closed,) * 3, shape=shape)
            return tuple(a * b for a, b in zip(e, share))

        def across(a, b):
            moved = jax.jvp(displacement, (field,), (a,))[1]
            return sum(float((v * m * w).sum()) for v, m, w in zip(volume, moved, b))

        there, back = across(one, other), across(other, one)
    assert abs(there) > 1.0
    assert there == pytest.approx(back, rel=1e-9)


@pytest.mark.parametrize("largest,within", [(-0.95, 0.02), (-0.6, 1e-5), (-0.3, 1e-7), (0.3, 1e-3), (3.0, 0.03)])
def test_the_step_returns_the_field_whose_displacement_it_is_given(largest, within, x64):
    """The displacement of a chosen field follows from the law alone; ``largest`` is 3 chi3 |E|^2 / eps_r. A negative chi3
    has a solution up to -1, and the passes of the step come nearer to it the further it is from there."""
    shape, rng = (6, 5, 4), np.random.default_rng(11)

    def cells_of(edge, t):
        return edge + np.roll(edge, -1, t)

    def edges_of(cell, t):
        return cell + np.roll(cell, 1, t)

    for fields in ([rng.uniform(-1, 1, shape) for _ in range(3)], [np.zeros(shape), np.zeros(shape), np.where(np.arange(6) < 3, 1.0, 0.0)[:, None, None] * np.ones(shape)]):
        chi3 = rng.choice([0.0, 1.0, 1.0], shape)
        intensity = sum(cells_of(cells_of(e ** 2, (c + 1) % 3), (c + 2) % 3) / 4 for c, e in enumerate(fields))
        shares = [edges_of(edges_of(chi3 * intensity, (c + 1) % 3), (c + 2) % 3) / 4 for c in range(3)]
        scale = largest / 3 / max(v.max() for v in shares)
        given = [e * (1 + scale * v) for e, v in zip(fields, shares)]
        zero = [jnp.zeros(shape)] * 3
        state = init_state(shape)._replace(**{"e" + a: jnp.asarray(d) for a, d in zip(XYZ, given)})
        got, kept = kerr_step(state, zero, jnp.asarray(scale * chi3), (1.0,) * 3, periodic=(True,) * 3, high_wall=(False,) * 3, shape=shape,
                              falling=None if largest > 0 else (jnp.ones(shape, bool),) * 3)
        for e, d, a, part in zip(fields, given, (got.ex, got.ey, got.ez), kept):
            np.testing.assert_allclose(np.asarray(a), e, rtol=0, atol=within)
            np.testing.assert_allclose(np.asarray(a) + np.asarray(part), d, rtol=0, atol=1e-12)


@pytest.mark.parametrize("rows,largest,within", [((1, .1, .1, .1), -.95, 2e-2), ((1, .9934, .475, .585), -.6, 1e-4)])
def test_a_field_that_changes_from_edge_to_edge_is_solved_below_the_limit(rows, largest, within, x64):
    """Four Ex edges around every cell, two rows of period 2 each way: every cell has the same mean square, so every
    edge has the same index."""
    shape, zero = (2, 2, 2), jnp.zeros((2, 2, 2))
    field = np.broadcast_to(np.reshape(rows, (1, 2, 2)), shape)
    chi3 = largest / 3 / np.mean(np.square(rows))
    got, _ = kerr_step(init_state(shape)._replace(ex=jnp.asarray(field * (1 + largest / 3))), [zero] * 3, zero + chi3, (1.0,) * 3,
                       periodic=(True,) * 3, high_wall=(False,) * 3, shape=shape, falling=(jnp.ones(shape, bool),) * 3)
    np.testing.assert_allclose(np.asarray(got.ex), field, rtol=0, atol=within)


@pytest.mark.parametrize("chi3,within", [(-3, 1e-3), (-2, 1e-6), (-2.0, 1e-6), (3, 1e-3)])
def test_one_step_of_a_periodic_medium_solves_the_law_and_its_slope(chi3, within, x64):
    """A drive ``1 + chi3 / 10`` on every Ex edge leaves E = 1 at eps_r 10, whatever type chi3 has, and dE is
    ``1 / (1 + 0.3 chi3)`` of the drive's. A chi3 of -3 is at 95 % of the largest field that the law has."""
    grid = Grid(freq_max=10e9, domain=(2e-3,) * 3, dx=H, cpml_layers=0, periodic_axes=XYZ)
    materials = MaterialArrays(jnp.full(grid.shape, 10.0), jnp.zeros(grid.shape), jnp.ones(grid.shape))

    def field(drive):
        return run(grid, materials, 1, periodic=(True,) * 3, field_dtype=jnp.float64, kerr_chi3=jnp.full(grid.shape, chi3),
                   sources=[SourceSpec(*cell, "ex", jnp.asarray([drive])) for cell in np.ndindex(grid.shape)]).state.ex[1, 1, 1]

    value, slope = jax.value_and_grad(field)(1 + chi3 / 10)
    assert float(value) == pytest.approx(1.0, abs=within)
    if chi3 > -3:
        assert float(slope) == pytest.approx(1 / (1 + 0.3 * chi3), rel=2e-3)


def test_a_complex_chi3_is_refused():
    grid = Grid(freq_max=10e9, domain=(2e-3,) * 3, dx=H, cpml_layers=0, periodic_axes=XYZ)
    ones = jnp.ones(grid.shape)
    with pytest.raises(RfxRefusal, match="real chi3"):
        run(grid, MaterialArrays(ones, 0 * ones, ones), 1, periodic=(True,) * 3, kerr_chi3=jnp.full(grid.shape, 1 + 1j))
    with pytest.raises(RfxRefusal, match="real chi3"):
        Simulation(freq_max=10e9, domain=(2e-3,) * 3, dx=H).add_material("medium", eps_r=2.0, chi3=1j)


def test_the_slope_of_a_negative_chi3_exists_beside_a_field_of_any_strength():
    """Rows of a weak Ex, 1e-40 to 1e-2, stand beside rows of a strong one. The change of an index from pass to pass is
    then as small as the smallest numbers of single precision."""
    shape, zero = (2, 8, 2), jnp.zeros((2, 8, 2), jnp.float32)

    def strong(drive, weak):
        rows = jnp.asarray([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], jnp.float32) * drive
        rows = rows + weak * jnp.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], jnp.float32)
        state = init_state(shape)._replace(ex=jnp.broadcast_to(rows[None, :, None], shape))
        after, _ = kerr_step(state, [zero] * 3, zero - 2.0, (zero + 0.1,) * 3, periodic=(True,) * 3, high_wall=(False,) * 3,
                             shape=shape, falling=(jnp.ones(shape, bool),) * 3)
        return after.ex[0, 1, 0] + after.ex[0, 6, 0]

    for weak in 10.0 ** np.arange(-40, -1.5, 1.0):
        forward = jax.jvp(strong, (0.8, float(weak)), (1.0, 1.0))[1]
        backward = jax.grad(strong, argnums=(0, 1))(0.8, float(weak))
        assert np.isfinite(float(forward)) and float(forward) == pytest.approx(float(sum(backward)), rel=1e-4)


def _solved(y, over):
    """E of ``E + over E^3 = y``."""
    return float(min(np.roots([over, 0, 1, -y]), key=lambda z: abs(z.imag)).real)


@pytest.mark.parametrize("hold", ("permittivity", "conductivity", "pole", "film"))
def test_the_law_divides_by_all_that_the_edge_holds(hold, x64):
    """A field increment of 2 on an edge without curl: ``d E + chi3 E^3 = 2 d``, ``d`` from the closed form of each part."""
    chi3, eps_r, sheet = 0.6, 2.5, 40.0
    parts = dict(permittivity={}, conductivity=dict(sigma=3.0), pole=dict(debye_poles=[DebyePole(delta_eps=1.5, tau=4e-12)]), film={})[hold]
    sim = Simulation(freq_max=6e9, domain=(16 * H, 4 * H, 4 * H), dx=H, cpml_layers=0, precision="float64", boundary="pec")
    sim.add_material("medium", eps_r=eps_r, chi3=chi3, **parts)
    sim.add(Box((-H,) * 3, (17 * H, 5 * H, 5 * H)), material="medium")
    if hold == "film":
        sim.add_thin_conductor(Box((0, 0, 2 * H), (16 * H, 4 * H, 2 * H)), sigma_bulk=1 / (sheet * 1e-7), thickness=1e-7)
    sim.add_source((8 * H, 2 * H, 2 * H), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 2.0, 0.0))
    sim.add_probe((8 * H, 2 * H, 2 * H), "ex")
    dt = float(sim._build_grid().dt)
    d = eps_r + dict(permittivity=0.0, conductivity=3.0 * dt / (2 * EPS_0), pole=1.5 * dt / (2 * 4e-12 + dt),
                     film=dt / (2 * EPS_0 * sheet * H))[hold]
    got = float(np.asarray(sim.run(n_steps=1, skip_preflight=True).time_series)[-1, 0])
    assert got == pytest.approx(_solved(2.0, chi3 / 4 / d), rel=1e-6)


@pytest.mark.parametrize("x", (12e-3, 4e-3))
def test_both_faces_of_a_kerr_body_beside_an_absorber_hold_half_of_each_material(x):
    """The edge's permittivity is 1.5. Two of its four cells hold chi3, and in each the edge is one of four:
    ``1.5 E + E^3 / 8 = 1.5 * 2``."""
    sim = Simulation(freq_max=15e9, domain=(16e-3,) * 3, dx=H, cpml_layers=4, boundary="cpml")
    sim.add_material("medium", eps_r=2.0, chi3=1.0)
    sim.add(Box((4e-3,) * 3, (12e-3,) * 3), material="medium")
    sim.add_source((x, 8e-3, 8e-3), "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 2.0, 0.0))
    sim.add_probe((x, 8e-3, 8e-3), "ez")
    got = float(np.asarray(sim.run(n_steps=1, skip_preflight=True).time_series)[-1, 0])
    assert got == pytest.approx(_solved(2.0, 1 / 8 / 1.5), rel=1e-5)


def test_a_cell_that_is_partly_metal_loses_the_same_share_of_the_nonlinear_part(x64):
    """Without curl the displacement of an edge falls by its free share at every step, the drive's included, and E follows
    from it."""
    sim = Simulation(freq_max=6e9, domain=(0.016, 0.004, 0.004), dx=H, cpml_layers=0, precision="float64",
                     boundary=BoundarySpec(x="pec", y="periodic", z="periodic"))
    sim.add_material("medium", eps_r=2.0, chi3=0.5)
    sim.add(Box((-H,) * 3, (17 * H, 5 * H, 5 * H)), material="medium")
    for j, k in np.ndindex(4, 4):
        sim.add_source((8 * H, j * H, k * H), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 2.0, 0.0))
    sim.add_probe((8 * H, 0, 0), "ex")
    metal = 0.02 * jnp.ones(sim._build_grid().shape)
    got = np.asarray(sim.forward(n_steps=6, pec_occupancy_override=metal, skip_preflight=True).time_series, float)[:, 0]
    np.testing.assert_allclose(got, [_solved(2.0 * 0.98 ** (4 * n), 0.25) for n in range(1, 7)], rtol=1e-6)


def test_a_box_without_loss_keeps_its_energy(x64):
    """All edges of a periodic box, a block of eps_r 2 with 3 chi3 |E|^2 / eps_r near 0.2 at its strongest."""
    shape = (8, 7, 6)
    sim = Simulation(freq_max=20e9, domain=tuple(n * H for n in shape), dx=H, cpml_layers=0, precision="float64",
                     boundary=BoundarySpec(x="periodic", y="periodic", z="periodic"))
    sim.add_material("block", eps_r=2.0, chi3=0.03)
    sim.add(Box((2e-3, 2e-3, 2e-3), (6e-3, 5e-3, 5e-3)), material="block")
    for c, at in (("ez", (0, 0, 0)), ("ex", (7e-3, 1e-3, 0))):
        sim.add_source(at, c, amplitude_kind="current", waveform=GaussianPulse(f0=20e9, bandwidth=0.8, amplitude=1e-6))
    for c in ("ex", "ey", "ez", "hx", "hy", "hz"):
        for p in np.ndindex(*shape):
            sim.add_probe(tuple(a * H for a in p), c)
    steps = 6000
    y = np.asarray(sim.run(n_steps=steps, skip_preflight=True).time_series, float).reshape(steps, 6, *shape)
    block = np.zeros(shape)
    block[2:6, 2:5, 2:5] = 1.0
    energy, inside = 0.0, 0.0
    for c in range(3):
        square, eps_r = y[:, c] ** 2, 1.0 + block
        for t in range(3):
            if t != c:
                eps_r = (eps_r + np.roll(eps_r, 1, t)) / 2
        energy = energy + (square * eps_r).sum((1, 2, 3)) / 2
        for t in range(3):
            if t != c:
                square = (square + np.roll(square, -1, t + 1)) / 2
        inside = inside + square
    energy = (energy + 0.75 * 0.03 * (inside ** 2 * block).sum((1, 2, 3)))[:-1]
    energy = energy + 0.5 * (y[:-1, 3:] * y[1:, 3:]).sum((1, 2, 3, 4)) * MU_0 / EPS_0
    share = 1.5 * 0.03 * (inside * block).max()
    first, last = energy[1000:2000].mean(), energy[-1000:].mean()
    assert share > 0.1
    assert abs(last / first - 1) < 5e-5


def test_edges_without_chi3_keep_their_bits():
    rng = np.random.default_rng(5)
    shape = (6, 5, 4)
    fields = [jnp.asarray(rng.normal(size=shape), jnp.float32) for _ in range(3)]
    chi3 = jnp.zeros(shape, jnp.float32).at[3:].set(0.2)
    stored = [jnp.zeros(shape, jnp.float32) for _ in range(3)]
    state = init_state(shape)._replace(ex=fields[0], ey=fields[1], ez=fields[2])
    after, kept = kerr_step(state, stored, chi3, (1.0, 1.0, 1.0), periodic=(False,) * 3, high_wall=(False,) * 3, shape=shape)
    for before, value, part in zip(fields, (after.ex, after.ey, after.ez), kept):
        np.testing.assert_array_equal(np.asarray(value)[:3], np.asarray(before)[:3])
        assert (np.asarray(value)[3:] != np.asarray(before)[3:]).all() and not np.asarray(part)[:3].any()


@pytest.mark.parametrize("entry", ("run", "forward"))
@pytest.mark.parametrize("parts,x,refused", [
    (dict(R=50.0, L=1e-9, topology="series"), 5e-3, True), (dict(L=1e-9, topology="parallel"), 5e-3, True),
    (dict(R=50.0, L=1e-9, topology="series"), 3e-3, True),
    (dict(R=50.0, C=1e-13, topology="parallel"), 5e-3, False), (dict(R=50.0, L=1e-9, topology="series"), 9e-3, False)])
def test_an_element_solved_with_its_edge_is_refused_on_a_kerr_edge(entry, parts, x, refused):
    """At x = 3 mm two media of opposite chi3 meet: their mean is zero, and the law of the edge is not linear."""
    sim = Simulation(freq_max=10e9, domain=(0.012, 0.008, 0.008), dx=H, boundary="pec", cpml_layers=0)
    sim.add_material("medium", eps_r=2.0, chi3=1e-6)
    sim.add_material("opposite", eps_r=2.0, chi3=-1e-6)
    sim.add(Box((0.0, 0.0, 0.0), (0.007, 0.008, 0.008)), material="medium")
    sim.add(Box((0.0, 0.0, 0.0), (0.003, 0.008, 0.008)), material="opposite")
    sim.add_lumped_rlc((x, 4e-3, 4e-3), "ez", **parts)
    sim.add_source((x, 4e-3, 2e-3), "ez", amplitude_kind="current", waveform=GaussianPulse(f0=5e9))
    if refused:
        with pytest.raises(RfxUnsupported, match="Kerr material"):
            getattr(sim, entry)(n_steps=2, skip_preflight=True)
    else:
        getattr(sim, entry)(n_steps=2, skip_preflight=True)


def test_the_gradient_to_the_strength_of_a_kerr_body_with_loss_meets_the_difference():
    """eps_r, a conductivity and chi3 share one edge law, so the derivative passes through all of them."""
    def energy(eps):
        sim = Simulation(freq_max=15e9, domain=(12e-3,) * 3, dx=H, cpml_layers=0, boundary="pec")
        sim.add_material("medium", eps_r=2.0, sigma=0.5, chi3=0.1)
        sim.add(Box((3e-3,) * 3, (9e-3,) * 3), material="medium")
        sim.add_source((6e-3,) * 3, "ez", amplitude_kind="current",
                       waveform=lambda t: 3e-9 * jnp.exp(-((t - 1e-10) / 4e-11) ** 2))
        sim.add_probe((8e-3, 6e-3, 6e-3), "ez")
        grid = sim._build_grid()
        base = sim._assemble_materials(grid)[0].eps_r
        return jnp.sum(sim.forward(n_steps=160, eps_override=jnp.where(base > 1.5, eps, base),
                                   skip_preflight=True).time_series ** 2)
    slope = float(jax.grad(energy)(2.0))
    assert slope == pytest.approx(float(energy(2.02) - energy(1.98)) / 0.04, rel=2e-2)


@pytest.mark.parametrize("share", (0.0, 0.1))
def test_the_slope_to_chi3_exists_at_a_linear_start(share, x64):
    """A field increment A on an edge without curl leaves y = E / A with y + q y^3 = 1, q = chi3 A^2 / eps_r."""
    def level(q):
        sim = Simulation(freq_max=6e9, domain=(16 * H, H, H), dx=H, cpml_layers=0, precision="float64",
                         boundary=BoundarySpec(x="pec", y="periodic", z="periodic"))
        sim.add_material("medium", eps_r=2.5, chi3=q * 2.5 / 4)
        sim.add(Box((-H,) * 3, (17 * H, 2 * H, 2 * H)), material="medium")
        sim.add_source((8 * H, 0, 0), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 2.0, 0.0))
        sim.add_probe((8 * H, 0, 0), "ex")
        return sim.forward(n_steps=4, skip_preflight=True).time_series[-1, 0] / 2
    value, slope = (float(v) for v in jax.value_and_grad(level)(share))
    y = min(np.roots([share, 0, 1, -1]) if share else [1.0], key=lambda z: abs(np.imag(z))).real
    assert value == pytest.approx(y, rel=1e-6)
    assert slope == pytest.approx(-y ** 3 / (1 + 3 * share * y * y), rel=1e-6)


def test_a_traced_chi3_of_zero_is_refused_with_a_completed_ring_down():
    """Its derivative would be completed as a sum of fixed poles, which the response to chi3 is not."""
    from rfx.ringdown import RingdownSpec

    def reading(chi3):
        sim = Simulation(freq_max=10e9, domain=(0.010, 0.010, 0.004), dx=H, boundary="pec", cpml_layers=0)
        sim.add_material("medium", eps_r=2.0, chi3=chi3)
        sim.add(Box((0, 0, 0), (0.010, 0.010, 0.004)), material="medium")
        sim.add_port((3e-3, 3e-3, 0.0), "ez", extent=4e-3, impedance=50.0, waveform=GaussianPulse(f0=5e9))
        found = sim.forward(n_steps=64, ringdown=RingdownSpec(), port_s11_freqs=jnp.asarray([5e9]), skip_preflight=True)
        return jnp.abs(found.s_params[0, 0, 0])
    with pytest.raises(RfxUnsupported, match="Kerr"):
        jax.grad(reading)(0.0)
