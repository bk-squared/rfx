"""Whatever puts a current on an E edge acts through that edge's own law, in the same step.

For one edge, with S = J - curl H per unit volume, a step solves
    eps (E' - E) / dt + g (E' + E) / 2 + (P' - P) / dt + (current of a lumped element) / area = S .
The laws below are written from that line and use no rfx function. ``J`` is read from the same drive on a bare edge.
"""
import jax
import numpy as np
import pytest

import rfx
from rfx import Box, DebyePole, LorentzPole, Simulation, SnapshotSpec
from rfx.boundaries.spec import BoundarySpec
from tests._multi_device_scene import host_devices
from tests._x64_compat import enable_x64

EPS_0, MU_0 = 8.8541878128e-12, 1.25663706212e-6
H, F0, OHM, R_SHEET, CHI3 = 1e-3, 5e9, 50.0, 377.0, .05
STEPS = {"uniform": np.ones(9) * H, "graded": np.array([1., 1., 1.1, .9, 1.2, 1., 1., 1., 1.]) * H}
DRIVES = "current", "lumped port", "wire port"


class Plain:
    eps, g = 3.0, .4

    def __init__(self, dt, dual=H):
        self.dt, self.dual, self.area = dt, dual, dual * H

    def __call__(self, e, s, g, others=0.0):
        a, b = self.eps * EPS_0 / self.dt, (self.g + g) / 2
        return (s + e * (a - b)) / (a + b)


class Debye(Plain):
    eps, strength, tau, p = 2.0, 20.0, 8.3e-12, 0.0

    def __call__(self, e, s, g, others=0.0):
        dt, a = self.dt, self.eps * EPS_0 / self.dt
        keep, gain = (2 * self.tau - dt) / (2 * self.tau + dt), EPS_0 * self.strength * dt / (2 * self.tau + dt)
        new = (s + e * (a - g / 2) - ((keep - 1) * self.p + gain * e) / dt) / (a + g / 2 + gain / dt)
        self.p = keep * self.p + gain * (new + e)
        return new


class Lorentz(Plain):
    eps, g, omega, delta, kappa, p, before = 2.0, 0.0, 2e11, 2e10, 3 * 2e11 ** 2, 0.0, 0.0

    def __call__(self, e, s, g, others=0.0):
        dt, d = self.dt, self.delta * self.dt
        p = (2 * self.p - (1 - d) * self.before + dt ** 2 * (EPS_0 * self.kappa * e - self.omega ** 2 * self.p)) / (1 + d)
        s, self.before, self.p = s - (p - self.p) / dt, self.p, p
        return Plain.__call__(self, e, s, g)


class Drude(Lorentz):
    omega, delta, kappa = 0.0, 3e10, 4e11 ** 2


class Kerr(Plain):
    """D = eps0 (2 + chi3 |E|^2) E. |E|^2 of a cell is the sum of the mean squares of its four edges of each component,
    and an edge takes the mean of its four cells. After two steps the edge's four Ez neighbours and the eight Ex and Ey
    edges that meet its ends also hold a field: ``others`` has the two values where chi3 is zero."""
    square = 0.0

    def __call__(self, e, s, g, others=(0.0, 0.0)):
        half = g * self.dt / (2 * EPS_0)
        linear = ((2 - half + CHI3 * self.square) * e + self.dt * s / EPS_0) / (2 + half), *others
        fields = linear
        for _ in range(100):
            cell = (fields[0] ** 2 + 2 * fields[1] ** 2 + 4 * fields[2] ** 2) / 4
            squares = cell, cell / 2 + fields[1] ** 2 / 8, cell / 2 + fields[2] ** 2 / 4
            fields = tuple(y / (1 + CHI3 * q / d) for y, q, d in zip(linear, squares, (2 + half, 2, 2)))
        self.square = squares[0]
        return fields[0]


class Sheet(Plain):
    def __call__(self, e, s, g, others=0.0):
        g += 1 / (R_SHEET * self.dual)
        a = np.exp(-g * self.dt / EPS_0)
        return a * e + (1 - a) / g * s


class Series(Plain):
    r, l, c, i, v = 25.0, .8e-9, .4e-12, 0.0, 0.0

    def __call__(self, e, s, g, others=0.0):
        dt, a = self.dt, EPS_0 / self.dt
        z = 2 * self.l / dt + self.r + (dt / 2 / self.c if self.c else 0.0)
        past, y = 2 * self.l * self.i / dt - self.v, H / 2 / z / self.area
        new = (s + e * (a - g / 2 - y) - past / z / self.area) / (a + g / 2 + y)
        mean = (H * (new + e) / 2 + past) / z
        self.i, self.v = 2 * mean - self.i, self.v + (dt / self.c * mean if self.c else 0.0)
        return new


class Inductor(Series):
    r, l, c = 0.0, 1e-9, 0.0


class ParallelRC(Plain):
    def __call__(self, e, s, g, others=0.0):
        self.eps, self.g = 1 + .2e-12 * H / self.area / EPS_0, H / (80.0 * self.area)
        return Plain.__call__(self, e, s, g)


LAWS = {
    "plain": (Plain, dict(eps_r=3., sigma=.4)),
    "debye": (Debye, dict(eps_r=2., debye_poles=[DebyePole(Debye.strength, Debye.tau)])),
    "lorentz": (Lorentz, dict(eps_r=2., lorentz_poles=[LorentzPole(Lorentz.omega, Lorentz.delta, Lorentz.kappa)])),
    "drude": (Drude, dict(eps_r=2., lorentz_poles=[LorentzPole(0., Drude.delta, Drude.kappa)])),
    "kerr": (Kerr, dict(eps_r=2., chi3=CHI3)),
    "sheet": (Sheet, None),
    "series RLC": (Series, dict(R=25., L=.8e-9, C=.4e-12, topology="series")),
    "inductor": (Inductor, dict(L=1e-9, topology="series")),
    "parallel RC": (ParallelRC, dict(R=80., C=.2e-12, topology="parallel")),
}
SHEET = dict(sigma_bulk=np.pi * F0 * MU_0 / R_SHEET ** 2, surface_impedance_f0=F0)


def first_two_steps(law, drive, mesh, entry, size, precision="float64", **options):
    """Ez on the driven edge at node (4, 4, 4) of a closed box after steps one and two, and dt."""
    widths = STEPS[mesh]
    sim = Simulation(domain=(float(widths.sum()), 9 * H, 9 * H), dx=H, freq_max=10e9, boundary="pec", precision=precision,
                     **({"dx_profile": widths} if mesh == "graded" else {}))
    x = float(widths[:4].sum())
    if law == "sheet":
        sim.add_thin_conductor(Box((x, 0., 0.), (x, 9 * H, 9 * H)), **SHEET)
    elif law and "eps_r" in LAWS[law][1]:
        sim.add_material("m", **LAWS[law][1])
        sim.add(Box((-1.,) * 3, (1.,) * 3), material="m")
    grid = sim._build_realized_grid()
    edge, low = (tuple(float(grid.node_of(a, i)) for a, i in enumerate(cell)) for cell in ((4, 4, 4), (4, 4, 3)))
    if law in ("series RLC", "inductor", "parallel RC"):
        sim.add_lumped_rlc(edge, "ez", **LAWS[law][1])
    wave = rfx.CustomWaveform(lambda t: size * (1. - .3 * t / grid.dt))
    if drive == "current":
        sim.add_source(edge, "ez", waveform=wave, amplitude_kind="current")
    elif drive == "lumped port":
        sim.add_port(edge, "ez", impedance=OHM, waveform=wave)
    else:
        sim.add_port(low, "ez", impedance=OHM, extent=3 * H, waveform=wave)
    sim.add_probe(edge, "ez")
    record = getattr(sim, entry)(n_steps=2, skip_preflight=True, **({"compute_s_params": False} if entry == "run" else {}),
                                 **options).time_series
    return np.asarray(record, float)[:, 0], float(grid.dt)


def by_hand(law, bare, drive, mesh, dt):
    left, right = STEPS[mesh][3:5]
    dual = (left + right) / 2
    area, port = dual * H, {"current": 0.0, "lumped port": 1 / OHM, "wire port": 3 / OHM}[drive]
    g, loops = port * H / area, dt / MU_0 * ((1 / left + 1 / right) / dual + 2 / H ** 2)
    low, high = EPS_0 / dt - g / 2, EPS_0 / dt + g / 2
    j = high * bare[0], high * bare[1] - low * bare[0] + loops * bare[0]
    edge = LAWS[law][0](dt, dual)
    one = edge(0.0, j[0], g)
    beside = dt ** 2 / (2 * EPS_0 * MU_0) * one / H ** 2
    return np.array([one, edge(one, j[1] - loops * one, g, (beside, 0.0 if drive == "wire port" else beside))])


PAIRS = [(law, drive) for law in LAWS for drive in DRIVES]


@pytest.mark.parametrize("mesh, entry", [("uniform", "run"), ("uniform", "forward"), ("graded", "run"), ("graded", "forward")])
@pytest.mark.parametrize("law, drive", PAIRS)
def test_source_and_ports(law, drive, mesh, entry):
    if law == "kerr" and mesh == "graded":
        pytest.skip("refused on a graded mesh")
    with enable_x64():
        size = 1e-6 if drive == "current" else 1.0
        bare, dt = first_two_steps(None, drive, mesh, entry, size)
        if law == "kerr":
            size, bare = size / abs(bare[0]), bare / abs(bare[0])
        got, same = first_two_steps(law, drive, mesh, entry, size)
        assert same == dt
        np.testing.assert_allclose(got, by_hand(law, bare, drive, mesh, dt), rtol=1e-7 if law == "kerr" else 1e-9)


def on_metal(wall, drive, mesh, sigma, **options):
    """A closed box with a metal wall below, and a drive along y on the wall's surface."""
    widths = STEPS[mesh]
    sim = Simulation(domain=(float(widths.sum()), 9 * H, 9 * H), dx=H, freq_max=10e9, boundary="pec",
                     **({"dx_profile": widths} if mesh == "graded" else {}), **options)
    z = 3 * H if wall == "solid" else 0.0
    metal = Box((0., 0., 0.), (float(widths.sum()), 9 * H, z))
    if wall == "solid":
        sim.add(metal, material="pec")
    if sigma:
        sim.add_wall_loss(sigma_bulk=sigma, f0=F0, **({"shape": metal} if wall == "solid" else {"faces": "z_lo"}))
    x, wave = float(widths[:4].sum()), rfx.CustomWaveform(lambda t: 1. + 0. * t)
    if drive == "current":
        sim.add_source((x, 4 * H, z), "ey", waveform=wave, amplitude_kind="current")
    elif drive == "lumped port":
        sim.add_port((x, 4 * H, z), "ey", impedance=OHM, waveform=wave)
    else:
        sim.add_port((x, 4 * H, z), "ey", impedance=OHM, extent=3 * H, waveform=wave)
    sim.add_probe((x, 4 * H, z + H), "ey")
    return sim


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("wall, drive", [(wall, drive) for wall in ("solid", "domain face") for drive in DRIVES
                                         if (wall, drive) != ("solid", "lumped port")])
def test_a_drive_on_a_lossy_wall_is_refused(wall, drive, mesh, entry):
    """A wall loss gives a metal edge a law of its own. A drive along that edge is refused, as on a perfect metal."""
    with pytest.raises(ValueError, match="is dead.*(Declared PEC wall|Realized conductor)|shorted by realized PEC"):
        getattr(on_metal(wall, drive, mesh, 5.8e7), entry)(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
def test_a_lumped_port_opens_its_edge_of_a_lossy_solid_as_of_a_perfect_one(mesh, entry):
    """A lumped port on a metal solid takes its edge out of the metal. With a surface resistance near zero the field is
    that of the perfect metal; with a real one it is not."""
    with enable_x64():
        perfect, near, copper = (np.asarray(getattr(on_metal("solid", "lumped port", mesh, sigma, precision="float64"), entry)(
            n_steps=60, skip_preflight=True).time_series)[:, 0] for sigma in (0.0, 1e30, 5.8e3))
    assert np.abs(near - perfect).max() < 1e-9 * np.abs(perfect).max()
    assert np.abs(copper - perfect).max() > 1e-3 * np.abs(perfect).max()


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("law, drive", [(law, drive) for law in ("debye", "sheet", "series RLC", "inductor")
                                         for drive in DRIVES[:2]])
def test_source_and_ports_on_two_devices(law, drive, mesh):
    size, devices = 1e-6 if drive == "current" else 1.0, host_devices(2)
    bare, dt = first_two_steps(None, drive, mesh, "run", size, "float32", devices=devices)
    got, _ = first_two_steps(law, drive, mesh, "run", size, "float32", devices=devices)
    np.testing.assert_allclose(got, by_hand(law, bare, drive, mesh, dt), rtol=2e-5)


def front(law):
    """Ez of a plane wave from a row of sources at node 2, at every x node and step, the absorber's cells included."""
    sim = Simulation(domain=(6 * H, 2 * H, 2 * H), dx=H, freq_max=10e9, precision="float64", cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    if law == "sheet":
        for j in range(2):
            sim.add_thin_conductor(Box((0., j * H, 0.), (6 * H, j * H, 2 * H)), **SHEET)
    elif law:
        sim.add_material("m", **LAWS[law][1])
        sim.add(Box((-1.,) * 3, (1.,) * 3), material="m")
    grid = sim._build_realized_grid()
    for j in range(2):
        for k in range(2):
            sim.add_source((2 * H, j * H, k * H), "ez", amplitude_kind="current",
                           waveform=rfx.CustomWaveform(lambda t: 1e-3 * (1. - .1 * t / grid.dt)))
    result = sim.run(n_steps=14, compute_s_params=False, skip_preflight=True,
                     snapshot=SnapshotSpec(interval=1, components=("ez",), slice_axis=2, slice_index=1))
    return np.asarray(result.snapshots["ez"])[:, :, 1], int(grid.pad_x_lo), float(grid.dt)


@pytest.mark.parametrize("law", ["debye", "lorentz", "drude", "sheet"])
def test_absorber(law):
    """The front moves one node per step. With t0, t1 the edge's answer to a unit S at once and one step later, over the
    bare edge's t0, the first value at the k-th node is ``t0 ** k`` times the bare one. Second over first is
    ``c + k t1 / t0 - x t0``: a node keeps its field for one step, or sends it to the H beside it and back. ``c`` and
    ``x`` belong to the mesh and the absorber; the bare and the lossy medium give them."""
    with enable_x64():
        records = {name: front(name) for name in (None, "plain", law)}
        _, pad, dt = records[None]

        def answer(name):
            edge = LAWS[name][0](dt)
            now = edge(0.0, 1.0, 0.0)
            return now * EPS_0 / dt, edge(now, 0.0, 0.0) / now

        def ratio(name, k):
            values = records[name][0][:, pad + 1 + k]
            assert values[k - 1] != 0.0 and not values[:k - 1].any()
            return values[k - 1], values[k] / values[k - 1]

        (p0, p1), (t0, t1) = answer("plain"), answer(law)
        for k in range(1, 6 + 6):
            (bare, bare_next), (plain, plain_next), (got, got_next) = (ratio(name, k) for name in records)
            x = (k * (1 - p1) - (bare_next - plain_next)) / (1 - p0)
            if k < 5:
                assert x == pytest.approx(2 * k * dt ** 2 / (EPS_0 * MU_0 * H ** 2), rel=1e-6)
            assert plain / bare == pytest.approx(p0 ** k, rel=1e-6)
            assert got / bare == pytest.approx(t0 ** k, rel=1e-6), k
            assert got_next == pytest.approx(bare_next - k + x + k * t1 - x * t0, rel=1e-6), k
