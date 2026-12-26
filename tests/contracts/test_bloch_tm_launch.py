"""Signed TM incidence on a vacuum periodic cell, measured with physical probes."""
import numpy as np
import pytest

from rfx import Simulation
from rfx.probes import fresnel_r_tm


def cell():
    return Simulation(freq_max=15e9, dx=.001, cpml_layers=12,
                      domain=(.056, .007, .004),
                      boundary=dict(x="cpml", y="periodic", z="periodic"))


@pytest.mark.parametrize("direction,sign", [("+x", 1), ("-x", -1)])
@pytest.mark.parametrize("angle", [-30., 30.])
def test_physical_tm_launch(direction, sign, angle):
    sim = cell()
    f = 10e9
    sim.add_tfsf_source(polarization="p", angle_deg=angle, direction=direction,
                        f0=f, bandwidth=.14, margin=6)
    sim.add_vector_probe((.027, .001, .001))
    for point in ((.027, .005, .001), (.027, .001, .003),
                  (.004, .001, .001), (.052, .001, .001)):
        sim.add_probe(point, "ey")
    run = sim.run(n_steps=1700, compute_s_params=False)
    v = np.asarray(run.time_series)
    np.testing.assert_array_equal(v, sim.forward(n_steps=len(v)).time_series)
    peak = np.max(abs(v[:, 1]))
    assert peak > 0
    assert np.max(abs(v[:, 8:])) < 1e-3 * peak
    assert np.max(abs(v[:, 2:5] * [1, 376.73, 376.73])) < 1e-5 * peak

    dt, h, c = float(run.dt), float(run.grid.dx), 299792458.
    ky = sign * 2*np.pi*f/c * np.sin(np.radians(angle))
    py = np.sin(ky*h/2)
    p = np.sin(np.pi*f*dt)*h/(c*dt)
    px = sign * np.sqrt(p**2 - py**2)
    kx = 2*np.arcsin(px)/h
    a = np.exp(-2j*np.pi*f*dt*np.arange(len(v))) @ v
    observed = a[[6, 7, 0, 5]] * [1, 1, 1, 376.73031367] / a[1]
    expected = [np.exp(-1j*ky*.004), 1, -py/px*np.exp(-.5j*(kx-ky)*h),
                p/px*np.exp(-.5j*kx*h-1j*np.pi*f*dt)]
    np.testing.assert_allclose(observed, expected, atol=.01, rtol=0)


@pytest.mark.parametrize("settings", [dict(angle_deg=.01), dict(angle_deg=30, phi_deg=45),
                                      dict(angle_deg=30, method="methodB")])
def test_unsupported_tm_geometry_refused(settings):
    with pytest.raises(ValueError, match="angle_deg|phi_deg|method"):
        cell().add_tfsf_source(polarization="p", **settings)


def test_tm_interface_zero_and_normal_limit():
    assert fresnel_r_tm(np.degrees(np.arctan(2)), 4.) < 1e-14
    assert fresnel_r_tm(0., 4.) == pytest.approx(1/3)


def test_face_drive_ends_after_a_narrow_pulse_near_cutoff():
    import jax
    import jax.numpy as jnp
    from rfx.sources.tfsf import tfsf_from_declaration
    from rfx.sources.tfsf_2d import update_tfsf_2d_e, update_tfsf_2d_h

    sim = Simulation(freq_max=16e9, dx=.001, cpml_layers=20, domain=(.070, .004, .004),
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
    sim.add_tfsf_source(polarization="p", angle_deg=60., f0=10.73e9, bandwidth=.025, margin=10)
    grid = sim.freeze_mesh()
    h, dt = float(grid.dx), float(grid.dt)
    n = round(48e-9/dt)
    cfg, line = tfsf_from_declaration(sim._tfsf, grid, 16e9, n_steps=n, dtype=jnp.float32)
    lo, hi = cfg.i0_x, cfg.i0_x + cfg.x_hi - cfg.x_lo

    def step(line, i):
        half = update_tfsf_2d_h(cfg, line, h, dt)
        faces = jnp.stack([line.ez_2d[lo, 0], line.ez_2d[hi+1, 0], half.hy_2d[lo-1, 0], half.hy_2d[hi, 0]])
        return update_tfsf_2d_e(cfg, half, h, dt, i*dt), faces

    faces = abs(np.asarray(jax.lax.scan(step, line, jnp.arange(n))[1]))
    assert np.max(faces[n//4:] / faces.max(axis=0)) < 5e-7


@pytest.mark.parametrize("wall,sign", [("pec", -1), ("pmc", 1)])
@pytest.mark.parametrize("direction", ["+x", "-x"])
def test_declared_wall_at_the_far_end_reflects_tm(direction, wall, sign):
    f, angle = 10e9, 30.
    lo_hi = {"lo": "cpml", "hi": wall} if direction == "+x" else {"lo": wall, "hi": "cpml"}
    spectra = []
    for x in ("cpml", lo_hi):
        sim = Simulation(freq_max=15e9, dx=.001, cpml_layers=12, domain=(.056, .007, .004),
                         boundary=dict(x=x, y="periodic", z="periodic"))
        sim.add_tfsf_source(polarization="p", angle_deg=angle, direction=direction,
                            f0=f, bandwidth=.14, margin=6)
        sim.add_probe((.027, .001, .001), "ey")
        run = sim.run(n_steps=2400, compute_s_params=False)
        v = np.asarray(run.time_series)[:, 0]
        spectra.append(np.exp(-2j*np.pi*f*float(run.dt)*np.arange(len(v))) @ v)
    dt, h, c = float(run.dt), .001, 299792458.
    ky = 2*np.pi*f/c * np.sin(np.radians(angle))
    kx = 2*np.arcsin(np.sqrt((np.sin(np.pi*f*dt)*h/(c*dt))**2 - np.sin(ky*h/2)**2))/h
    to_wall = .056 - .027 if direction == "+x" else .027
    np.testing.assert_allclose(spectra[1]/spectra[0] - 1, sign * np.exp(-2j*kx*to_wall), atol=.01, rtol=0)


@pytest.mark.parametrize("angle,polarization", [(0., "ez"), (30., "ez"), (30., "p")])
@pytest.mark.parametrize("place,where", [(.0015, "x<"), (.0525, "x>")])
def test_a_slab_outside_the_launch_planes_is_refused(angle, polarization, place, where):
    """No incident wave reaches it: its transmission read 1.00000 where the same slab inside gives 0.973."""
    from rfx import Box
    from rfx.errors import RfxRefusal

    def loaded(at):
        sim = cell()
        sim.add_material("d", eps_r=4.)
        sim.add(Box((at, 0., 0.), (at + .001, .007, .004)), material="d")
        sim.add_tfsf_source(polarization=polarization, angle_deg=angle, f0=10e9, bandwidth=.14, margin=6)
        return sim

    for entry in ("run", "forward"):
        with pytest.raises(RfxRefusal, match=f"vacuum outside the total-field slab.*{where}"):
            getattr(loaded(place), entry)(n_steps=2)
    loaded(.028).run(n_steps=2)


def test_a_carrier_without_a_travelling_wave_on_the_mesh_is_refused():
    """2.5 cells per wavelength: the Yee relation has no real longitudinal wave number."""
    import jax
    from rfx.errors import RfxRefusal

    def sim(f0):
        made = Simulation(freq_max=180e9, dx=.001, cpml_layers=8, domain=(.032, .004, .003),
                          boundary=dict(x="cpml", y="periodic", z="periodic"))
        made.add_tfsf_source(polarization="p", angle_deg=10., f0=f0, bandwidth=.1, margin=4)
        return made

    with pytest.raises(RfxRefusal, match="carries no travelling plane wave"):
        sim(120e9).run(n_steps=2)
    sim(60e9).run(n_steps=2)
    kept = cell()
    kept.add_tfsf_source(polarization="ez", angle_deg=30., f0=120e9, bandwidth=.1, margin=6)
    kept.forward(n_steps=2, skip_preflight=True)
    with pytest.raises(RfxRefusal, match="carries no travelling plane wave"):
        kept.forward(n_steps=2, tfsf_angle_override=np.float32(10.), skip_preflight=True)
    with pytest.raises(Exception, match="carries no travelling plane wave"):
        jax.block_until_ready(jax.jit(lambda angle: kept.forward(
            n_steps=2, tfsf_angle_override=angle, skip_preflight=True).time_series)(10.))


def test_oblique_bloch_refuses_half_precision_fields():
    from rfx.errors import RfxUnsupported

    sim = Simulation(freq_max=15e9, dx=.001, cpml_layers=12, domain=(.056, .007, .004), precision="mixed",
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
    sim.add_tfsf_source(polarization="p", angle_deg=30., f0=10e9, bandwidth=.14, margin=6)
    with pytest.raises(RfxUnsupported, match="precision='mixed' with oblique Bloch"):
        sim.run(n_steps=2)


def _oblique_slab(angle, f0, freq_max=180e9):
    sim = Simulation(freq_max=freq_max, dx=.001, cpml_layers=8, domain=(.032, .004, .003),
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
    sim.add_tfsf_source(polarization="ez", angle_deg=angle, f0=f0, bandwidth=.1, margin=4)
    sim.add_probe((.016, .001, .001), "ez")
    return sim


@pytest.mark.parametrize("override", [None, 1.])
def test_oblique_carrier_below_nyquist_required(override):
    from rfx.errors import RfxRefusal

    sim = _oblique_slab(1. if override is None else 2., 560e9, 650e9)
    with pytest.raises(RfxRefusal, match=r"560 GHz.*Nyquist.*262\.25\d* GHz"):
        if override is None:
            sim.run(n_steps=32)
        else:
            sim.forward(n_steps=32, tfsf_angle_override=override)


@pytest.mark.parametrize("skip", [False, True])
def test_carrier_propagation_uses_only_the_solved_angle(skip):
    import jax

    sim = _oblique_slab(85., 151e9)
    expected = _oblique_slab(60., 151e9).forward(n_steps=256, skip_preflight=skip).time_series
    assert np.max(np.abs(expected)) > .5

    def solve(angle):
        return sim.forward(n_steps=256, tfsf_angle_override=angle, skip_preflight=skip).time_series

    np.testing.assert_array_equal(solve(60.), expected)
    traced = jax.jit(solve)(60.)
    np.testing.assert_allclose(traced, expected, atol=1.e-4 * np.max(np.abs(expected)), rtol=0.)


def _low_level_bloch(dtype, decay, steps):
    import rfx
    from rfx.core.yee import init_materials
    from rfx.sources.tfsf import tfsf_from_declaration

    sim = _oblique_slab(30., 10e9)
    grid = sim.freeze_mesh()
    wave = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, dtype=np.float32)
    options = dict(boundary="cpml", cpml_axes="x", periodic=(False, True, True), tfsf=wave, field_dtype=dtype)
    materials = init_materials(grid.shape)
    if decay:
        return rfx.run_until_decay(grid, materials, max_steps=steps, check_interval=steps, **options)
    return rfx.run(grid, materials, steps, **options)


@pytest.mark.parametrize("decay", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "float64"])
def test_low_level_bloch_refuses_incompatible_field_dtype(dtype, decay):
    import jax
    import jax.numpy as jnp
    from rfx.errors import RfxUnsupported

    with jax.enable_x64(dtype == "float64"):
        with pytest.raises(RfxUnsupported, match=rf"field_dtype.*{dtype}.*complex64"):
            _low_level_bloch(getattr(jnp, dtype), decay, 2)


def test_low_level_bloch_default_and_float32_agree_at_decay_cap():
    fixed = _low_level_bloch(None, False, 96).state.ez
    assert fixed.dtype == np.complex64 and np.max(np.abs(fixed)) > 0
    for dtype in (None, np.float32):
        capped = _low_level_bloch(dtype, True, 96).state.ez
        assert capped.dtype == np.complex64
        np.testing.assert_array_equal(capped, fixed)
