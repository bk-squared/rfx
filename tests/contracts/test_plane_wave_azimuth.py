"""A plane wave whose plane of incidence is turned about x, on a periodic cell with unequal sides."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.grid import C0
from rfx.measurement.oblique import ObliquePhase

F0, H, ANGLE = 10e9, 1e-3, 30.
PERIODIC = dict(y="periodic", z="periodic")


def _cell(polarization, phi, *, direction="+x", angle=ANGLE, sides=(5, 3), wall="cpml", block=None):
    sim = Simulation(freq_max=15e9, dx=H, cpml_layers=12, domain=(.040, sides[0] * H, sides[1] * H),
                     boundary=dict(x=dict(lo="cpml", hi=wall), **PERIODIC))
    if block is not None:
        sim.add_material("block", eps_r=6.)
        (y0, y1), (z0, z1) = block
        sim.add(Box((.037, y0 * H, z0 * H), (.040, y1 * H, z1 * H)), material="block")
    sim.add_tfsf_source(polarization=polarization, angle_deg=angle, phi_deg=phi, direction=direction,
                        f0=F0, bandwidth=.14, margin=6)
    return sim


def _wave(phi, sign=1, angle=ANGLE):
    k = sign * 2 * np.pi * F0 / C0 * np.sin(np.radians(angle))
    ky, kz = k * np.cos(np.radians(phi)), k * np.sin(np.radians(phi))
    y, z = np.sin(ky * H / 2), np.sin(kz * H / 2)
    size = sign * np.hypot(y, z)
    return ky, kz, y / size, z / size


def _spectrum(run):
    record = np.asarray(run.time_series)
    return np.exp(-2j * np.pi * F0 * float(run.dt) * np.arange(len(record))) @ record


@pytest.mark.parametrize("direction,sign", [("+x", 1), ("-x", -1)])
@pytest.mark.parametrize("phi", [25., 130.])
@pytest.mark.parametrize("polarization", ["s", "p"])
def test_the_wave_has_the_declared_direction_and_polarization(polarization, phi, direction, sign):
    sim = _cell(polarization, phi, direction=direction)
    for point in ((.020, .001, .001), (.020, .004, .001), (.020, .001, .002), (.003, .003, .002), (.037, .003, .002)):
        for component in ("ey", "ez"):
            sim.add_probe(point, component)
    run = sim.run(n_steps=1700, compute_s_params=False)
    record = np.asarray(run.time_series)
    np.testing.assert_array_equal(record, sim.forward(n_steps=len(record)).time_series)
    incident = np.max(np.hypot(record[:, 0], record[:, 1]))
    assert incident > .5
    assert np.max(abs(record[:, 6:])) < 1e-4 * incident

    ky, kz, y, z = _wave(phi, sign)
    a = _spectrum(run).reshape(5, 2)
    np.testing.assert_allclose(a[1] / a[0], np.exp(-3j * ky * H), atol=1e-3, rtol=0)
    np.testing.assert_allclose(a[2] / a[0], np.exp(-1j * kz * H), atol=1e-3, rtol=0)
    ey, ez = a[0] * np.exp([.5j * ky * H, .5j * kz * H])
    along, across = y * ey + z * ez, -z * ey + y * ez
    wrong, right = (along, across) if polarization == "s" else (across, along)
    assert abs(wrong) < 1e-3 * abs(right)


@pytest.mark.parametrize("phi,axis,sign", [(0., "ez", 1), (90., "ey", -1)])
def test_s_joins_the_two_te_lines(phi, axis, sign):
    records = []
    for polarization, turn in (("s", phi), (axis, 0.)):
        sim = _cell(polarization, turn)
        sim.add_probe((.020, .003, .002), axis)
        records.append(np.asarray(sim.run(n_steps=600, compute_s_params=False).time_series))
    np.testing.assert_allclose(records[0], sign * records[1], atol=1e-4 * abs(records[1]).max(), rtol=0)


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_turning_the_scene_and_the_wave_keeps_both_reflections(polarization):
    """A quarter turn about x takes a point (y, z) of the cell to (side - z, y)."""
    def reflection(sides, block, phi):
        out = []
        for x, loaded, wall in ((.020, None, "cpml"), (.003, block, "pec")):
            sim = _cell(polarization, phi, sides=sides, block=loaded, wall=wall)
            for j, k in np.ndindex(sides):
                for component in ("ey", "ez"):
                    sim.add_probe((x, j * H, k * H), component)
            ky, kz, y, z = _wave(phi)
            turn = np.exp(1j * (ky * np.arange(sides[0])[:, None] + kz * np.arange(sides[1])) * H)
            cells = _spectrum(sim.run(n_steps=2000, compute_s_params=False)).reshape(*sides, 2)
            ey, ez = np.mean(cells * turn[..., None], axis=(0, 1)) * np.exp([.5j * ky * H, .5j * kz * H])
            out.append(np.array([y * ey + z * ez, -z * ey + y * ez]))
        return out[1] / out[0][0 if polarization == "p" else 1]

    first = reflection((5, 4), ((1, 4), (1, 2)), 25.)
    turned = reflection((4, 5), ((2, 3), (1, 4)), 115.)
    fixed = reflection((5, 4), ((1, 4), (1, 2)), 115.)
    np.testing.assert_allclose(turned, first, atol=1e-4, rtol=0)
    assert np.max(abs(fixed - first)) > 1e-2


def test_a_traced_angle_keeps_the_azimuth():
    def record(declared, **options):
        sim = _cell("p", 25., angle=declared)
        sim.add_probe((.020, .003, .002), "ez")
        return sim.forward(n_steps=400, skip_preflight=True, **options).time_series

    expected = np.asarray(record(35.))
    traced = jax.jit(lambda angle: record(30., tfsf_angle_override=angle))(35.)
    np.testing.assert_allclose(traced, expected, atol=1e-4 * abs(expected).max(), rtol=0)
    assert np.max(abs(np.asarray(record(30.)) - expected)) > 1e-2 * abs(expected).max()


@pytest.mark.parametrize("normal", [0, 1, 2])
def test_planes_take_the_phase_of_both_axes(normal):
    rng = np.random.default_rng(5705)
    shape, turns = (3, 4, 5), (0., .3, -.7)
    field = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    phase = ObliquePhase(.3 / H, 1, H, second=(-.7 / H, 2, H))
    ramp = np.exp(-1j * sum(t * i for t, i in zip(turns, np.indices(shape))))
    expected = np.take(np.real(field * ramp), 2, axis=normal)
    actual = phase.physical_plane(jnp.take(jnp.asarray(field), 2, axis=normal), normal, 2, None)
    np.testing.assert_allclose(actual, expected, atol=9 * np.spacing(np.float32(abs(expected).max())), rtol=0)


@pytest.mark.parametrize("settings,error,message", [
    (dict(polarization="ez", angle_deg=30.), RfxUnsupported, "requires polarization='s' or 'p'"),
    (dict(polarization="s", angle_deg=0.), ValueError, "angle_deg=0 does not have"),
    (dict(polarization="s", angle_deg=30., method="methodB"), RfxUnsupported, "method='bloch'"),
    (dict(polarization="s", angle_deg=30., theta_deg=10.), ValueError, "require closed_box=True"),
])
def test_an_azimuth_no_line_carries_is_refused(settings, error, message):
    sim = Simulation(freq_max=15e9, dx=H, cpml_layers=12, domain=(.040, .005, .003), boundary=dict(x="cpml", **PERIODIC))
    with pytest.raises(error, match=message):
        sim.add_tfsf_source(phi_deg=45., **settings)


@pytest.mark.parametrize("phi", [.5, 90.5, 180.])
def test_a_wave_too_short_for_the_cells_is_refused_at_every_azimuth(phi):
    """Its phase turns by more than half a wavelength per cell on one axis, so the cells would show it reversed."""
    sim = Simulation(freq_max=200e9, dx=H, cpml_layers=12, domain=(.040, .004, .003), boundary=dict(x="cpml", **PERIODIC))
    sim.add_tfsf_source(polarization="s", angle_deg=87., phi_deg=phi, f0=154e9, bandwidth=.05, margin=6)
    with pytest.raises(RfxRefusal, match="no travelling plane wave"):
        sim.run(n_steps=2, compute_s_params=False, skip_preflight=True)


@pytest.mark.parametrize("cell", [.7e-3, 1e-3, 1.4e-3])
def test_a_diagonal_wave_beyond_the_source_line_is_refused_on_every_cell(cell):
    """The mesh carries the wave, its phases along y and z together pass half a wavelength per cell. One problem in
    three sizes: the answer does not hang on the rounding of the cell."""
    def model(share, angle=60.):
        sim = Simulation(freq_max=.15 / cell * 1e9, dx=cell, cpml_layers=12, domain=(40 * cell, 4 * cell, 3 * cell),
                         boundary=dict(x="cpml", **PERIODIC))
        limit = 299792458. / (2 * cell * np.sin(np.radians(60.)) * 2**.5)
        sim.add_tfsf_source(polarization="s", angle_deg=angle, phi_deg=45., f0=share * limit, bandwidth=.03, margin=6)
        for at in (3, 20, 37):
            sim.add_dft_plane_probe(axis="x", coordinate=at * cell, component="ez", name=str(at),
                                    freqs=jax.numpy.array([share * limit]))
        return sim
    for share in (1., 1.2):
        with pytest.raises(RfxRefusal, match="two together"):
            model(share).run(n_steps=2, compute_s_params=False, skip_preflight=True)
        with pytest.raises(RfxRefusal, match="two together"):
            model(share, 30.).forward(n_steps=2, skip_preflight=True, tfsf_angle_override=60.)
    planes = model(.99).run(n_steps=1500, compute_s_params=False, skip_preflight=True).dft_planes
    before, inside, behind = (abs(np.asarray(planes[str(at)].accumulator)[0, 0, 0]) for at in (3, 20, 37))
    assert max(before, behind) < 1e-4 * inside


def _near_the_line_limit(share, angle, phi, polarization="s", direction="+x"):
    """An empty cell whose carrier at 80 degrees uses ``share`` of what the source line carries."""
    turn = np.radians(float(phi))
    f0 = share * C0 / (2 * H * np.sin(np.radians(80.)) * (abs(np.cos(turn)) + abs(np.sin(turn))))
    sim = Simulation(freq_max=1.5 * f0, dx=H, cpml_layers=12, domain=(.040, .004, .003),
                     boundary=dict(x="cpml", **PERIODIC))
    sim.add_tfsf_source(polarization=polarization, angle_deg=angle, phi_deg=phi, direction=direction, f0=f0,
                        bandwidth=.03, margin=6)
    return sim


@pytest.mark.parametrize("phi", [np.float32(45.), np.float16(135.), np.float32(-50.), 90.])
def test_the_line_limit_does_not_hang_on_the_number_that_declares_the_azimuth(phi):
    for share in (.99991, 1.):
        with pytest.raises(RfxRefusal, match="two together"):
            _near_the_line_limit(share, 80., phi).run(n_steps=2, compute_s_params=False, skip_preflight=True)
        with pytest.raises(RfxRefusal, match="two together"):
            _near_the_line_limit(share, 60., phi).forward(n_steps=2, skip_preflight=True, tfsf_angle_override=80.)


@pytest.mark.parametrize("phi,polarization,direction", [
    (45., "s", "+x"), (np.float32(135.), "p", "+x"), (90., "p", "-x"), (.01, "s", "+x")])
def test_the_derivative_in_the_angle_holds_up_to_the_line_limit(phi, polarization, direction):
    """The phase of the line against its closed form in double precision, and a probe behind it."""
    model = _near_the_line_limit(.9998, 80., phi, polarization, direction)
    model.add_probe((.020, .001, .001), "ez" if phi != 90. else "ey")
    grid = model._build_grid()
    from rfx.sources.tfsf_2d import init_tfsf_2d, with_angle
    entry = model._tfsf
    cfg, _ = init_tfsf_2d(grid.nx, grid.ny, H, grid.dt, nz=grid.nz, cpml_layers=12, tfsf_margin=6, f0=entry.f0,
                          bandwidth=.03, amplitude=1., polarization=polarization, direction=direction, theta_deg=80.,
                          phi_deg=phi)

    def phase(angle):
        across = 2 * np.pi * entry.f0 / C0 * np.sin(np.radians(angle)) * H / 2
        turn = np.radians(float(phi))
        return 2 * np.arcsin(np.hypot(np.sin(across * np.cos(turn)), np.sin(across * np.sin(turn))))
    step = 1e-5
    expected = (phase(80. + step) - phase(80. - step)) / (2 * step)
    for number in (jnp.float32, jnp.float16):
        slope = jax.jacfwd(lambda angle: with_angle(cfg, angle).k_transverse * H)(number(80.))
        assert abs(float(slope)) == pytest.approx(expected, rel=2e-3)

    def record(angle):
        return model.forward(n_steps=60, skip_preflight=True, tfsf_angle_override=angle).time_series
    _, change = jax.jvp(record, (jnp.float32(80.),), (jnp.float32(1.),))
    assert np.isfinite(np.asarray(change)).all()


def test_an_azimuth_on_a_graded_mesh_is_refused():
    sim = Simulation(freq_max=15e9, dx=H, cpml_layers=12, domain=(.040, .005, .003), boundary=dict(x="cpml", **PERIODIC),
                     dz_profile=np.array([1e-3, .5e-3, .5e-3, 1e-3]))
    sim.add_tfsf_source(polarization="s", angle_deg=30., phi_deg=45., f0=F0, bandwidth=.14)
    for entry in (sim.run, sim.forward):
        with pytest.raises((ValueError, RfxUnsupported), match="uniform"):
            entry(n_steps=2)
