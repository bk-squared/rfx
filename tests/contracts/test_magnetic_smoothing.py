"""Magnetic interfaces at staggered electric and magnetic samples."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from rfx import Box, Cylinder, GaussianPulse, Simulation, Sphere, slab_coefficients
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import AccuracyWarning, RfxUnsupported
from rfx.geometry.smoothing import smoothed_shape_pairs
from rfx.grid import C0
from rfx.sources.wire_radius import LATTICE_RADIUS
from rfx.model.materials import with_components
from rfx.model.tensor_operands import attach_run_tensor, finish_tensor_operands, smoothed_eps

MM = 1e-3
BAND = np.linspace(5e9, 8e9, 9)
PITCHES = (MM, .5 * MM, .25 * MM)


def _model(sim, mode=True, pin=None):
    graded = sim._uses_nonuniform_mesh
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    assemble = sim._assemble_materials_nu if graded else sim._assemble_materials
    cells = assemble(grid)[0]
    if pin is not None:
        from rfx.sources.wire_radius import stamp_wire_radius
        cells = stamp_wire_radius(grid, cells, "ey", .0001, [pin])
    base = with_components(cells, grid, periodic=tuple(a in grid.periodic_axes for a in "xyz"))
    edges = smoothed_eps(sim, grid, base, smoothed_shape_pairs(sim, grid)[0], mode)
    return grid, base.components, attach_run_tensor(base, finish_tensor_operands(base, edges, None)).components


def _slab_scene(h, matched, loaded=True):
    faces = (.020 + (.4 * h if matched else 0.), .026 + .4 * h)
    sim = Simulation(freq_max=12e9, domain=(.050, .002, .002), dx=h, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"), cpml_layers=14)
    if loaded:
        eps, mu = (3., 3.) if matched else (1., 4.)
        sim.add_material("slab", eps_r=eps, mu_r=mu)
        sim.add(Box((faces[0], 0., 0.), (faces[1], .002, .002)), material="slab")
    return sim, faces


def _airy(faces):
    phase = 2 * np.pi * BAND * 2 * (faces[1] - faces[0]) / C0
    t = 1 / np.abs(np.cos(phase) + 1.25j * np.sin(phase))
    return np.stack((.75 * np.abs(np.sin(phase)) * t, t))


def _plane_wave(h, matched):
    """Harmonic normal incidence on the assembled Yee line with a unit outgoing wave at the right."""
    sim, faces = _slab_scene(h, matched)
    grid, base, solved = _model(sim)
    eps = np.asarray(solved.tensor.eps[2])[:, 0, 0]
    step = 2j * h * np.sin(np.pi * BAND * grid.dt) / (C0 * grid.dt)
    half_phase = np.exp(-1j * np.arcsin(step.imag / 2))

    def scatter(mu):
        electric, magnetic = np.ones_like(step), half_phase
        for e, m in zip(eps[::-1], np.asarray(mu[1])[::-1, 0, 0]):
            electric = electric - step * m * magnetic
            magnetic = magnetic - step * e * electric
        incident = (magnetic + electric / half_phase) / (half_phase + 1 / half_phase)
        return np.abs(np.stack((electric / incident - 1, 1 / incident)))

    return scatter(base.mu_update), scatter(solved.mu_update), faces


def _pulse(h, matched):
    runs = []
    for loaded in (False, True):
        sim, faces = _slab_scene(h, matched, loaded)
        sim.add_tfsf_source(f0=6.5e9, bandwidth=.9, polarization="ez", direction="+x")
        for name, x in (("reflected", .012), ("transmitted", .038)):
            sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(BAND), name=name)
            sim.add_probe((x, .001, .001), "ez")
        steps = int(np.ceil(5e-9 / sim._build_grid().dt))
        result = sim.run(n_steps=steps, skip_preflight=True, subpixel_smoothing=True)
        assert result.settling_witness["status"] == "pass", result.settling_witness
        runs.append(result)
    out = slab_coefficients(runs[1], runs[0], reflected="reflected", transmitted="transmitted", faces=faces)
    return np.abs(np.stack((out.reflection, out.transmission)))


def test_matched_slab():
    """Every bin drops quadratically with h, versus linearly with only E smoothed."""
    old, new, _ = zip(*(_plane_wave(h, True) for h in PITCHES))
    before, after = np.array(old)[:, 0], np.array(new)[:, 0]
    assert np.all(after.max(axis=1) <= [.00730, .00185, .00047]), after
    order = np.log2(before[0] / before[-1]) / 2
    assert np.all((order > .8) & (order < 1.2)), before
    assert np.all(after[1:] < .31 * after[:-1]) and np.max(after[-1]) < 1e-3, after


def test_magnetic_slab():
    """With one face on a mesh line and one 0.4 cell off, |R| and |T| meet Airy at second order, against first."""
    old, new = [], []
    for h in PITCHES:
        before, after, faces = _plane_wave(h, False)
        reference = _airy(faces)
        old.append(np.max(np.abs(before - reference), axis=1))
        new.append(np.max(np.abs(after - reference), axis=1))
        assert np.all(np.abs(20 * np.log10(after / reference)) < 2)
    old, new = np.array(old), np.array(new)
    assert np.all(new <= [[.00191, .00120], [.00040, .00027], [.000091, .000061]]), new
    assert np.all(old <= [[.034, .023], [.015, .010], [.007, .0045]]), old
    assert np.all(new[1:] < .31 * new[:-1]) and np.max(new[-1]) < 2e-4, new
    assert np.all(old[1:] > .4 * old[:-1]) and np.all(old > 5 * new), old


@pytest.mark.slow
@pytest.mark.parametrize("matched", [True, False])
def test_pulsed_slab(matched):
    """With CPML, both TF/SF spectra follow the outgoing Yee line on all three meshes."""
    for h in PITCHES:
        _, response, _ = _plane_wave(h, matched)
        np.testing.assert_allclose(_pulse(h, matched), response, atol=1e-4, rtol=0)


def _closed_form(tm):
    """PEC box, z-normal interface. TM has tangential H. TE has a normal H component."""
    kt2 = (1 + tm) * (np.pi / .024) ** 2

    def determinant(f):
        q2 = np.array([4., 1.]) * (2 * np.pi * f / C0) ** 2 - kt2
        q = np.sqrt(q2 + 0j)
        c, d = np.cos(.006 * q)
        a, b = .006 * np.sinc(.006 * q / np.pi)
        if tm:
            return (q2[0] * a * d + q2[1] * b * c).real
        return (a * d + b * c / 4).real

    return brentq(determinant, 4e9, 8e9) if tm else brentq(determinant, 6e9, 13e9)


def _resonance(sim, lo, hi, *, smoothing=True):
    dt = float(sim._build_grid().dt)
    n = int(np.ceil(4e-9 / dt))
    out = sim.forward(n_steps=n, subpixel_smoothing=smoothing, skip_preflight=True)
    signal = np.asarray(out.time_series, dtype=float).ravel()[n // 4:]
    window = signal * np.hanning(len(signal))
    time = dt * np.arange(len(window))

    def peak(f):
        return -abs(np.sum(window * np.exp(2j * np.pi * f * time)))

    f = min(np.arange(lo, hi, 5e7), key=peak)
    assert lo < f < hi - 5e7
    return minimize_scalar(peak, bounds=(f - 1e8, f + 1e8), method="bounded").x


def _cavity(h, tm):
    sim = Simulation(freq_max=15e9, domain=(.024, .024, .012), dx=h, boundary="pec", snap="declared")
    sim.add_material("layer", mu_r=4.)
    sim.add(Box((0., 0., 0.), (.024, .024, .006)), material="layer")
    component = "ez" if tm else "ey"
    sim.add_source((.012, .012, .004), component, waveform=GaussianPulse(f0=11e9, bandwidth=.8),
                   amplitude_kind="field")
    sim.add_probe((.012, .012, .008), component)
    grid = sim._build_grid()
    assert np.isclose((grid.shape[2] - 1) * h, .012) and grid.shape[2] % 2 == 0
    f = _closed_form(tm)
    return _resonance(sim, .88 * f, 1.12 * f)


@pytest.mark.parametrize("tm", [True, False], ids=["tangential", "normal"])
def test_half_filled_cavity(tm):
    """At an interface halfway through a cell both resonance errors decrease as h squared."""
    pitches = .012 / np.array([7, 11, 17])
    errors = np.abs(np.array([_cavity(float(h), tm) for h in pitches]) / _closed_form(tm) - 1)
    assert np.all(errors[1:] < .55 * errors[:-1]) and errors[-1] < .01, errors


def _sphere(h, magnetic, *, smoothing=True):
    walls = dict.fromkeys("xyz", "pmc") if magnetic else "pec"
    sim = Simulation(freq_max=14e9, domain=(.020,) * 3, dx=h, boundary=walls, snap="declared")
    sim.add_material("sphere", mu_r=4. if magnetic else 1., eps_r=1. if magnetic else 4.)
    sim.add(Sphere((.010,) * 3, .0046), material="sphere")
    sim.add_source((.005, .010, .010), "ez", waveform=GaussianPulse(f0=11e9, bandwidth=.8),
                   amplitude_kind="field")
    sim.add_probe((.015, .010, .010), "ez")
    return _resonance(sim, 6e9, 11e9, smoothing=smoothing)


def test_sphere_resonances():
    """The dielectric sphere can be smoothed and the magnetic sphere can use the staircase."""
    pitches = (.002, .001, .000625)
    modes = np.array([[_sphere(h, m, smoothing=not m) for m in (False, True)] for h in pitches])
    assert np.all(np.diff(modes, axis=0) > 0), modes
    assert np.all(np.abs(modes[-1] / modes[-2] - 1) < .01), modes


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("trace", ["jit", "jvp", "vmap", "grad", "jit_vmap"])
def test_a_traced_permeability_at_a_cut_is_refused_by_name(trace, graded):
    """The mean needs a concrete permeability, whatever the value would be."""
    options = dict(dz_profile=np.array([1., 1., 1., 1., .9, 1.1, 1., 1.]) * MM) if graded else {}

    def energy(mu):
        sim = Simulation(freq_max=25e9, domain=(.008,) * 3, dx=MM, boundary="pec", snap="declared", **options)
        sim.add_material("layer", mu_r=mu)
        sim.add(Box((-.001, -.001, .003), (.009, .009, .0053)), material="layer")
        sim.add_source((.004, .004, .002), "ex")
        sim.add_probe((.004, .004, .006), "ex")
        return jnp.sum(sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=True).time_series ** 2)

    transform = {"jit": lambda: jax.jit(energy)(3.5), "jvp": lambda: jax.jvp(energy, (3.5,), (1.,)),
                 "grad": lambda: jax.grad(energy)(3.5), "vmap": lambda: jax.vmap(energy)(jnp.array([.5, 3.5])),
                 "jit_vmap": lambda: jax.jit(jax.vmap(energy))(jnp.array([.5, 3.5]))}
    with pytest.raises(RfxUnsupported, match="layer.*mu_r of Box 'layer' is traced.*concrete.*subpixel_smoothing=False"):
        transform[trace]()


@pytest.mark.parametrize("graded", [False, True])
def test_the_gradient_by_a_permeability_away_from_the_cut(graded):
    """A body on mesh planes keeps its derivative beside a layer that is averaged."""
    options = dict(dz_profile=np.array([1., 1., 1., 1., .9, 1.1, 1., 1.]) * MM) if graded else {}

    def energy(mu):
        sim = Simulation(freq_max=25e9, domain=(.008,) * 3, dx=MM, boundary="pec",
                         snap="declared", precision="float64", **options)
        sim.add_material("layer", mu_r=3.5)
        sim.add(Box((-.001, -.001, .003), (.009, .009, .0053)), material="layer")
        sim.add_material("cover", mu_r=mu)
        sim.add(Box((0., 0., .007), (.008,) * 3), material="cover")
        sim.add_source((.004, .004, .002), "ex", waveform=GaussianPulse(f0=25e9, bandwidth=.8),
                       amplitude_kind="field")
        sim.add_probe((.004, .004, .006), "ex")
        out = sim.forward(n_steps=80, skip_preflight=True, subpixel_smoothing=True, checkpoint=False)
        return jnp.sum(out.time_series ** 2)

    with jax.enable_x64(True):
        ad = jax.jit(jax.grad(energy))(jnp.asarray(2.))
        fd = (energy(2. + 1e-4) - energy(2. - 1e-4)) / 2e-4
    assert abs(fd) > 1e-5
    np.testing.assert_allclose(ad, fd, atol=0., rtol=1e-5)


def _scene(*, graded=False, periodic=False):
    options = {}
    if graded:
        z = np.full(12, MM)
        z[7:9] = (.9 * MM, 1.1 * MM)
        options["dz_profile"] = z
    boundary = BoundarySpec(x="periodic", y="pec", z="pec") if periodic else "pec"
    sim = Simulation(domain=(12 * MM,) * 3, dx=MM, freq_max=12e9,
                     snap="declared", boundary=boundary, **options)
    sim.add_material("matched", eps_r=3., mu_r=3.)
    sim.add_material("magnetic", mu_r=3.)
    sim.add_material("aircut", eps_r=1.)
    sim.add_material("dielectric", eps_r=3.)
    sim.add_source((2 * MM, 6 * MM, 6 * MM), "ez", amplitude_kind="current")
    sim.add_probe((2 * MM, 6 * MM, 6 * MM), "ez")
    return sim


def _slab(end):
    return Box((3 * MM,) * 3, (9 * MM, 9 * MM, end * MM))


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("mode", [True, "full_tensor"])
def test_magnetic_face(graded, mode):
    sim = _scene(graded=graded)
    sim.add(_slab(8.4), material="matched")
    _, _, c = _model(sim, mode)
    tangential = 1 + 2 * (.5 / 1.1 if graded else .4)
    normal_fill = .95 if graded else .9
    normal = 1 / (1 - normal_fill + normal_fill / 3)
    for axis, expected in enumerate((tangential, tangential, normal)):
        np.testing.assert_allclose(c.mu_update[axis][6, 6, 8], expected, rtol=1e-6)
    options = dict(n_steps=40, skip_preflight=True, subpixel_smoothing=mode)
    np.testing.assert_array_equal(sim.run(**options).time_series, sim.forward(**options).time_series)


def test_a_pin_keeps_its_increment_away_from_the_face_and_is_refused_beside_it():
    sim = _scene()
    sim.add(_slab(8.4), material="magnetic")
    inside = (6, 6, 6)
    _, base, c = _model(sim, pin=inside)
    around = [(axis, tuple(e)) for axis in (0, 2) for e in np.argwhere(np.asarray(base.mu_wire[axis]))]
    assert len(around) == 4
    for axis, edge in around:
        np.testing.assert_allclose(c.mu_update[axis][edge] / c.mu[axis][edge],
                                   1 + base.mu_wire[axis][edge] / base.mu[axis][edge], rtol=1e-6)
    with pytest.raises(NotImplementedError, match="edge.*beside the pin the permeability.*magnetic face"):
        _model(sim, pin=(6, 6, 8))


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("radius", [1e-4, LATTICE_RADIUS * MM])
def test_a_wire_port_beside_a_cut_magnetic_face_is_refused(entry, graded, radius):
    sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared", boundary="pec",
                     **(dict(dz_profile=np.full(12, MM)) if graded else {}))
    sim.add_material("magnetic", mu_r=3.)
    sim.add(Box((.002,) * 3, (.010, .010, .0064)), material="magnetic")
    sim.add_port((.006, .004, .006), "ey", impedance=50., extent=.004, radius=radius,
                 waveform=GaussianPulse(f0=6e9, bandwidth=.8))
    with pytest.raises(NotImplementedError, match=r"port\[0\].*permeability.*magnetic face"):
        getattr(sim, entry)(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


def test_a_guide_filled_to_its_walls_with_an_insert_between_mesh_lines():
    """Moving the outside of a wall-filling medium leaves the guided response unchanged."""
    def scatter(past):
        sim = Simulation(freq_max=12e9, domain=(.048, .022, .010), dx=MM, snap="declared", cpml_layers=8,
                         boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
        sim.add_material("fill", mu_r=1.5)
        sim.add_material("insert", mu_r=3.)
        sim.add(Box((-past,) * 3, (.048 + past, .022 + past, .010 + past)), material="fill")
        sim.add(Box((.020, -past, -past), (.0264, .022 + past, .010 + past)), material="insert")
        for x, direction in ((.010, "+x"), (.038, "-x")):
            sim.add_waveguide_port(x, direction=direction, mode=(1, 0), mode_type="TE", f0=9.5e9,
                                   bandwidth=.5, freqs=np.linspace(8e9, 11e9, 4))
        return np.asarray(sim.compute_waveguide_s_matrix(
            n_steps=300, normalize="flux", subpixel_smoothing=True, skip_preflight=True).s_params)

    np.testing.assert_allclose(scatter(0.), scatter(.002), atol=1e-6)


@pytest.mark.parametrize("graded", [False, True])
def test_aligned_and_dielectric_keep_existing_means(graded):
    for name, end in (("matched", 7.9 if graded else 8.), ("dielectric", 8.4)):
        sim = _scene(graded=graded)
        sim.add(_slab(end), material=name)
        _, base, c = _model(sim)
        for new, old in zip(c.mu_update, base.mu_update):
            assert new is old


def test_air_cut_across_periodic_seam():
    sim = _scene(periodic=True)
    sim.add(Box((.010, .003, .003), (.014, .009, .009)), material="matched")
    sim.add(Box((0., .004, .004), (.0016, .008, .008)), material="aircut")
    _, _, c = _model(sim)
    np.testing.assert_allclose(c.mu_update[1][1, 6, 6], 1.8, rtol=1e-6)
    np.testing.assert_allclose(c.mu_update[0][0, 6, 6], 1.5, rtol=1e-6)


@pytest.mark.parametrize("wall", ["pmc", "cpml"])
def test_magnetic_boundary(wall):
    sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared",
                     boundary=dict(x=wall, y="pec", z="pec"), cpml_layers=4)
    sim.add_material("layer", mu_r=4.)
    start = .0002 if wall == "pmc" else 0.
    sim.add(Box((start, .002, .002), (.0064, .010, .010)), material="layer")
    grid, _, c = _model(sim)
    if wall == "pmc":
        np.testing.assert_allclose(c.mu_update[0][0, 6, 6], 1 / (.4 + .6 / 4), rtol=1e-6)
        np.testing.assert_allclose(c.mu_update[1][0, 6, 6], .2 + .8 * 4, rtol=1e-6)
    else:
        assert grid.pad_x_lo == 4
        for component in c.mu_update:
            np.testing.assert_allclose(component[:grid.pad_x_lo, 6, 6], 4., rtol=1e-6)


def test_touching_magnetic_cylinders():
    sim = _scene()
    for low, high in ((.002, .0053), (.0053, .0094)):
        sim.add(Cylinder((.006, .006, (low + high) / 2), .0024, high - low), material="magnetic")
    with pytest.raises(RfxUnsupported, match="Cylinder.*magnetic.*grid-aligned Box faces"):
        _model(sim)


def test_magnetic_sphere_at_absorber_refuses_smoothing():
    from rfx.measurement.record_end import echo_delay_bound

    sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared", boundary="cpml", cpml_layers=4)
    sim.add_material("magnetic", mu_r=3.)
    sim.add(Sphere((.012, .006, .006), .003), material="magnetic")
    assert "as drawn" in str(sim.preflight().by_code("dielectric_at_absorber_seam")[0])
    assert echo_delay_bound(sim._build_grid(), sim=sim)["n_max"] >= np.sqrt(3.)
    with pytest.raises(RfxUnsupported, match="Sphere.*magnetic.*subpixel_smoothing=False"):
        sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


def test_remaining_refusals():
    sim = _scene()
    sim.add(_slab(8.4), material="matched")
    for mode, conformal in (("kottke_pec", False), (True, True)):
        with pytest.raises(RfxUnsupported, match="mu_r.*conformal_pec"):
            sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=mode, conformal_pec=conformal)


@pytest.mark.parametrize("mode", [True, "full_tensor", "kottke_pec"])
def test_uniform_mu_override_removes_the_magnetic_cut(mode):
    def record(name, **options):
        sim = _scene()
        sim.add(_slab(8.4), material=name)
        return sim.forward(n_steps=20, skip_preflight=True, subpixel_smoothing=mode, **options).time_series

    mu = jnp.ones(_scene()._build_grid().shape)
    np.testing.assert_array_equal(record("matched", mu_r_override=mu), record("dielectric"))
    layers = mu.at[:, :, :8].set(3.)
    np.testing.assert_array_equal(record("matched", mu_r_override=layers), record("dielectric", mu_r_override=layers))


@pytest.mark.parametrize("case", ["off", "disjoint", "replaced"])
def test_ordinary_materials_and_staircase_remain_usable(case):
    sim = _scene()
    sim.add(_slab(6.4 if case == "off" else 6.), material="matched")
    if case == "disjoint":
        sim.add(Sphere((6 * MM, 6 * MM, 9 * MM), 1.7 * MM), material="dielectric")
    if case == "replaced":
        sim.add(_slab(6.), material="dielectric")
        sim.add(Sphere((6 * MM, 6 * MM, 4.5 * MM), 1.3 * MM), material="aircut")
    result = sim.run(n_steps=20, subpixel_smoothing=(case != "off"))
    assert np.isfinite(result.time_series).all()


def _film(mu, *, graded=False, boundary="pec", eps=1.):
    sim = Simulation(freq_max=12e9, domain=(.012,) * 3, dx=MM, snap="declared",
                     boundary=boundary, cpml_layers=4,
                     **(dict(dz_profile=np.full(12, MM)) if graded else {}))
    sim.add_material("film", mu_r=mu, eps_r=eps)
    sim.add_material("back", eps_r=1.)
    for medium, stop in (("film", .0062), ("back", .0058)):
        sim.add(Box((.003,) * 3, (stop, .009, .009)), material=medium)
    sim.add_source((.004, .006, .006), "ez", amplitude_kind="current")
    sim.add_probe((.005, .006, .006), "ez")
    return sim


@pytest.mark.parametrize("entry,graded,mode", [("run", False, True), ("forward", True, "full_tensor")])
def test_courant_reads_the_invisible_film(entry, graded, mode):
    from rfx.errors import RfxRefusal
    options = dict(n_steps=2, skip_preflight=True, subpixel_smoothing=mode)
    def field(mu):
        return getattr(_film(mu, graded=graded), entry)(**options).time_series

    with pytest.raises(RfxUnsupported, match="film.*mu_r below 1"):
        field(.05)
    with pytest.raises(RfxUnsupported, match="mu_r of Box 'film' is traced"):
        jax.jvp(field, (.05,), (0.,))
    with pytest.raises(RfxRefusal, match="cell Courant limit"):
        getattr(_film(2., graded=graded, eps=.05), entry)(**options)
    assert np.isfinite(getattr(_film(2., graded=graded), entry)(**options).time_series).all()


@pytest.mark.parametrize("graded", [False, True])
def test_magnetic_partition_across_the_seam(graded):
    def read(intervals):
        sim = _scene(graded=graded, periodic=True)
        for low, high in intervals:
            sim.add(Box((low, .0032, .0032), (high, .0094, .0094)), material="magnetic")
        return np.asarray(_model(sim)[2].mu_update)

    one = read([(.0102, .0144)])
    np.testing.assert_allclose(one[0, 1, 3, 3], 1 + 2 * .8 ** 2, rtol=1e-6)
    pieces = [(.0102, .012), (0., .0013), (.0013, .0024)]
    for drawing in (pieces, pieces[::-1]):
        np.testing.assert_array_equal(read(drawing), one)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_current_monitor_sees_the_magnetic_film(entry):
    sim = _film(21., boundary="cpml")
    sim.add_current_moment_monitor((.001,) * 3, (.011,) * 3, block_size=.002, freqs=[3e9])
    with pytest.raises(RfxUnsupported, match="mu_r != 1.*magnetization"):
        getattr(sim, entry)(n_steps=2, subpixel_smoothing=True, skip_preflight=True)


@pytest.mark.parametrize("graded", [False, True])
def test_echo_bound_includes_the_peak_h_sample(graded):
    sim = _film(21., boundary="cpml", graded=graded)
    out = sim.run(n_steps=2, subpixel_smoothing=True, skip_preflight=True)
    assert np.sqrt(5.) <= float(out.settling_echo_bound["n_max"]) < 2.237
    from rfx.measurement.record_end import echo_delay_bound
    declared = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    assert declared["n_max"] >= out.settling_echo_bound["n_max"]
    assert declared["tau_max"] >= out.settling_echo_bound["tau_max"]


def test_magnetic_film_in_volume_readers():
    from types import SimpleNamespace
    from rfx.measurement.msl_planes import warn_msl_line_materials
    from rfx.measurement.rcs import _target_cells
    from rfx.measurement.record_end import echo_delay_bound
    from rfx.model.volume_medium import volume_eps_mu

    grid, _, solved = _model(_film(21.))
    materials = solved.cells_view._replace(components=solved)
    assert np.all(np.asarray(materials.mu_r) == 1.)
    assert _target_cells(materials)["x"] == (5, 6)
    np.testing.assert_allclose(np.max(volume_eps_mu(materials)), 5., rtol=1e-6)
    bound = echo_delay_bound(grid, materials=materials)
    np.testing.assert_allclose(bound["n_max"], np.sqrt(5.), rtol=1e-6)
    port = SimpleNamespace(direction="+x", n_probe_offset=3, name="line")
    span = dict(i_feed=4, j_lo=4, j_hi=7, k_lo=4, k_hi=8)
    with pytest.warns(AccuracyWarning, match="mu_r != 1"):
        warn_msl_line_materials("line", [port], [span], materials, None, None, [(4, 9)])


def test_partition_of_a_magnetic_corner_in_a_box():
    def read(pieces):
        sim = _scene()
        sim.add(Box((.001,) * 3, (.011,) * 3), material="matched")
        sim.add_material("insert", mu_r=7.)
        for x, z, stop, top in pieces:
            sim.add(Box((x, .0032, z), (stop, .0084, top)), material="insert")
        return np.asarray(_model(sim)[2].mu_update)

    across = [(.0032, .0032, .0084, .0056), (.0032, .0056, .0051, .0084)]
    upright = [(.0032, .0032, .0051, .0084), (.0051, .0032, .0084, .0056)]
    expected = read(across)
    assert expected[0, 4, 3, 3] == np.float32(3. + (7. - 3.) * .8**2)
    for drawing in (across[::-1], upright, upright[::-1]):
        np.testing.assert_array_equal(read(drawing), expected)


@pytest.mark.parametrize("axis,graded,mode", [(0, False, "full_tensor"), (1, False, True), (2, True, True)])
@pytest.mark.parametrize("high", [True, False])
def test_wall_normal_film_is_live(axis, graded, mode, high):
    walls = dict.fromkeys("xyz", "pec")
    walls["xyz"[axis]] = "pmc"
    sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, boundary=walls, snap="declared",
                     **(dict(dz_profile=np.full(12, MM)) if graded else {}))
    for name, mu, width in (("film", 5., 0.), ("back", 1., .0002)):
        lo, hi = [.003] * 3, [.009] * 3
        if high:
            hi[axis] = .012 - width
        else:
            lo[axis] = width
        sim.add_material(name, mu_r=mu, eps_r=1.5)
        sim.add(Box(tuple(lo), tuple(hi)), material=name)
    idx = [6] * 3
    idx[axis] = -1 if high else 0
    value = _model(sim, mode)[2].mu_update[axis][tuple(idx)]
    np.testing.assert_allclose(value, 1 / (.4 / 5. + .6), rtol=1e-6)


@pytest.mark.parametrize("wall,mu", [("periodic", 9.), ("pec", 4.)])
@pytest.mark.parametrize("mode", [True, "full_tensor"])
def test_filled_domain_keeps_its_walls_and_echo_bound(wall, mu, mode):
    from rfx.measurement.record_end import echo_delay_bound

    sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, boundary=dict.fromkeys("xyz", wall),
                     snap="declared")
    sim.add_material("host", eps_r=.5, mu_r=4.)
    sim.add_material("insert", eps_r=.5, mu_r=mu)
    sim.add(Box((0.,) * 3, (.012,) * 3), material="host")
    sim.add(Box((.0032,) * 3, (.0094,) * 3), material="insert")
    sim.add_source((.006,) * 3, "ez", amplitude_kind="field")
    sim.add_probe((.006,) * 3, "ez")
    grid, base, solved = _model(sim, mode)
    assert solved.mu_update[0][0, 6, 6] == 4.
    if wall == "pec":
        np.testing.assert_array_equal(base.mu_update, solved.mu_update)
    bound = echo_delay_bound(grid, sim=sim)
    run = sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=mode).settling_echo_bound
    for key in ("n_max", "tau_max"):
        assert bound[key] >= run[key]
    np.testing.assert_allclose(run["n_max"], np.sqrt(mu if wall == "periodic" else .5*mu), rtol=1.e-6)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("wall", ["pec", "pmc", "periodic", "cpml"])
def test_magnetic_sphere_refuses_smoothing(graded, wall):
    options = dict(dz_profile=np.array([1.] * 7 + [.9, 1.1, 1., 1., 1.]) * MM) if graded else {}
    sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared",
                     boundary=dict(x=wall, y="pec", z="pec"), cpml_layers=4, **options)
    sim.add_material("core", mu_r=4.)
    sim.add(Sphere((.0027, .0061, .0063), .0044), material="core")
    with pytest.raises(RfxUnsupported, match="Sphere.*core.*not a Box.*subpixel_smoothing=False"):
        _model(sim)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("wall", ["pec", "pmc", "periodic", "cpml"])
def test_painted_permeability(graded, wall):
    """Partitions, extra painters and other names keep the same field of mu, bit for bit."""
    from rfx.geometry._smoothing_refusal import admitted_magnetic_cut
    from rfx.geometry.magnetic_smoothing import smoothed_mu

    options = dict(dz_profile=np.array([1.] * 7 + [.9, 1.1, 1., 1., 1.]) * MM) if graded else {}
    walls = dict(x=wall, y="pec", z="pec")

    def read(mu, variant="whole"):
        sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared",
                         boundary=walls, cpml_layers=4, **options)
        sim.add_material("core", mu_r=4.)
        sim.add_material("alias", mu_r=mu)
        sim.add_material("rim", mu_r=7.)
        sim.add_material("air", mu_r=1.)
        host = Box((.0015, .002, .002), (.010,) * 3)
        patch = Box((.00324, .0032, .0032), (.0094,) * 3)
        if variant == "erased":
            sim.add(patch, material="rim")
            sim.add(patch, material="air")
        pair = [(host, "alias"), (Box((.0001, .0002, .003), (.0013, .002, .008)), "rim")]
        for shape, name in pair[::-1] if variant == "swapped" else pair:
            sim.add(shape, material=name)
        split = (.00324, .00537, .0094) if variant == "split" else (.00324, .0094)
        for lo, hi in zip(split, split[1:]):
            sim.add(Box((lo, .0032, .0032), (hi, .0094, .0094)), material="core")
        if variant == "redundant":
            sim.add(patch, material="core")
        grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
        cut = admitted_magnetic_cut(sim, grid, smoothed_shape_pairs(sim, grid)[0], True, False, None)
        media = (sim._assemble_materials_nu if graded else sim._assemble_materials)(grid)[0]
        cells = with_components(media, grid, periodic=(wall == "periodic", False, False)).components.mu
        return np.stack(smoothed_mu(cut, cells, jnp.float32))

    expected = read(4.)
    for variant in ("split", "redundant", "erased", "swapped"):
        np.testing.assert_array_equal(read(4., variant), expected)
    assert np.any(read(1.) != expected)


@pytest.mark.parametrize("variable", ["radius", "position", "mesh"])
def test_curved_interface_needs_concrete_geometry(variable):
    def read(x):
        opts = dict(dz_profile=jnp.full(12, x)) if variable == "mesh" else {}
        sim = Simulation(freq_max=12e9, domain=(.012,) * 3, dx=MM, snap="declared", boundary="pec", **opts)
        sim.add_material("core", mu_r=4.)
        center = (.005 + x, .006, .006) if variable == "position" else (.006,) * 3
        sim.add(Sphere(center, 3 * x if variable == "radius" else .003), material="core")
        return sim.forward(n_steps=2, subpixel_smoothing=True, skip_preflight=True).time_series

    with pytest.raises(RfxUnsupported, match="Sphere.*magnetic.*mu_r"):
        jax.jvp(read, (jnp.float32(MM),), (jnp.float32(1.),))


@pytest.mark.parametrize("wall", ["pec", "pmc", "periodic", "cpml"])
def test_courant_uses_live_wall_components(wall):
    from dataclasses import replace
    from rfx.errors import RfxRefusal
    from rfx.model.pole_stability import refuse_subluminal_cells

    grid, _, solved = _model(_film(2., boundary=dict(x=wall, y="pec", z="pec")))

    def check(field, component, plane):
        parts = list(solved.tensor.eps if field == "e" else solved.mu_update)
        parts[component] = parts[component].at[plane, 6, 6].set(.05)
        changed = (replace(solved, tensor=replace(solved.tensor, eps=tuple(parts))) if field == "e"
                   else replace(solved, mu=tuple(parts), mu_update=tuple(parts)))
        refuse_subluminal_cells(solved.cells_view._replace(components=changed), grid)

    for field, on_node, centered in (("h", 0, 1), ("e", 1, 0)):
        if wall != "periodic":
            check(field, centered, -1)
        if wall in ("pec", "cpml"):
            check(field, on_node, -1)
        with pytest.raises(RfxRefusal, match="cell Courant limit"):
            check(field, on_node, -2 if wall == "pec" else -1 - grid.pad_x_hi)


@pytest.mark.parametrize("graded", [False, True])
def test_dielectric_sphere_cuts_an_aligned_magnetic_box(graded):
    sim = _scene(graded=graded)
    sim.add(_slab(6.), material="matched")
    sim.add(Sphere((.006,) * 3, .002), material="aircut")
    with pytest.raises(RfxUnsupported, match="Sphere.*aircut.*interface of Box.*matched.*subpixel_smoothing=False"):
        sim.forward(n_steps=2, subpixel_smoothing=True, skip_preflight=True)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_disjoint_nonbox_blocks_a_magnetic_cut(entry):
    sim = _scene()
    sim.add(_slab(6.4), material="matched")
    sim.add(Cylinder((.006, .006, .009), .0014, .002), material="dielectric")
    with pytest.raises(RfxUnsupported, match="Box.*matched.*Cylinder.*dielectric.*grid-aligned Box faces"):
        getattr(sim, entry)(n_steps=2, subpixel_smoothing=True, skip_preflight=True)


@pytest.mark.parametrize("eps,mu", [(16., 1/16), (4., .25)])
def test_low_permeability_slab_refused_before_stepping(monkeypatch, eps, mu):
    from tests.admission import forbid_steps

    sim = Simulation(5e9, (.012, .006, .006), dx=MM,
                     boundary=BoundarySpec(x="pec", y="periodic", z="periodic"))
    sim.add_material("slab", eps_r=eps, mu_r=mu)
    sim.add(Box((.0034, 0., 0.), (.006,) * 3), material="slab")
    sim.add_source((.002, .003, .003), "ez", waveform=GaussianPulse(f0=4e9, bandwidth=.8))
    sim.add_probe((.008, .003, .003), "ez")
    forbid_steps(monkeypatch)
    with pytest.raises(RfxUnsupported, match="slab.*mu_r below 1.*grid-aligned Box faces.*subpixel_smoothing=False"):
        sim.run(n_steps=2, subpixel_smoothing=True, compute_s_params=False, skip_preflight=True)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("end,overhang", [
    (.008, 0.), (.008 + 1e-12, 0.), (.008 + 1e-9, 0.), (np.float32(.008000010), 0.),
    (.008 + 2e-8, 2e-8), (.008 + 1e-7, 1e-7),
])
@pytest.mark.parametrize("transform", ["plain", "jvp", "jit", "vmap"])
def test_near_node_first_h_is_independent_of_distant_box(graded, end, overhang, transform):
    from rfx.core.yee import MU_0

    profile = np.array([.9, 1.1] + [1.] * 10) * MM if graded else None

    def scene(mu):
        sim = Simulation(.1e9, (.012,) * 3, dx=MM, snap="declared", boundary="pec", dz_profile=profile)
        sim.add_material("mag", mu_r=1000.)
        sim.add(Box((.002,) * 3, (.010, .010, end)), material="mag")
        sim.add_material("aux", mu_r=mu)
        sim.add(Box((0.,) * 3, (.002,) * 3), material="aux")
        sim.add_source((.006, .006, .009), "ey", waveform=jnp.ones_like, amplitude_kind="field")
        sim.add_probe((.006, .0065, .0085), "hx")
        return sim

    def field(mu):
        return scene(mu).forward(n_steps=2, checkpoint=False, skip_preflight=True,
                                 subpixel_smoothing=True).time_series[1, 0]

    dt = scene(1.)._build_realized_grid().dt
    expected = dt / (MU_0 * (MM + 999 * overhang))
    plain = field(1.)
    np.testing.assert_allclose(plain, expected, atol=3 * np.spacing(np.float32(expected)), rtol=0.)
    if transform == "plain":
        result = field(2.)
    elif transform == "jvp":
        result, tangent = jax.jvp(field, (1.,), (0.,))
        assert tangent == 0.
    elif transform == "jit":
        result = jax.jit(field)(1.)
    else:
        result = jax.vmap(field)(jnp.array([1., 2.]))
    np.testing.assert_array_equal(result, plain)


@pytest.mark.parametrize("mode", [True, "full_tensor", "kottke_pec"])
def test_aligned_low_permeability_runs_without_a_notice(mode):
    import warnings

    sim = _scene()
    sim.add_material("core", eps_r=4., mu_r=.25)
    sim.add(_slab(6.), material="core")
    sim.add(Sphere((.006, .006, .009), .0016), material="aircut")
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        out = sim.run(n_steps=2, subpixel_smoothing=mode, compute_s_params=False, skip_preflight=True)
    assert np.isfinite(out.time_series).all()
    assert not any("not averaged" in str(w.message) for w in notices)


@pytest.mark.parametrize("graded", [False, True])
def test_alignment_roundoff_and_sampler_ties(graded):
    from rfx.geometry._smoothing_refusal import admitted_magnetic_cut

    sim = _scene(graded=graded)
    grid = sim._build_realized_grid()
    end = sum([MM] * 10)
    sim.add(Box((.002,) * 3, (.010, .010, end)), material="magnetic")
    pairs = smoothed_shape_pairs(sim, grid)[0]
    assert admitted_magnetic_cut(sim, grid, pairs, True, False, None) is None
    sim.add(Box((.002,) * 3, (.010, .010, .010 + 1e-9)), material="magnetic")
    pairs = smoothed_shape_pairs(sim, grid)[0]
    assert admitted_magnetic_cut(sim, grid, pairs, True, False, None) is None
    assert admitted_magnetic_cut(sim, grid, pairs, "full_tensor", False, None) is None
    assert admitted_magnetic_cut(sim, grid, pairs, "kottke_pec", False, None) is None
    assert admitted_magnetic_cut(sim, grid, pairs, True, True, None) is None


@pytest.mark.parametrize("graded", [False, True])
def test_pmc_gap_inside_node_band_is_closed(graded):
    from rfx.core.yee import MU_0

    profile = np.array([.8, 1.2] + [1.] * 10) * MM if graded else None
    end = np.float32(.260)
    expected = 1 / 1000
    for face in (end, float(end)):
        sim = Simulation(.01e9, (.260, .012, .012), dx=MM, dy_profile=profile,
                         boundary=dict(x="pmc", y="pec", z="pec"), snap="declared")
        sim.add_material("mag", mu_r=1000.)
        sim.add(Box((0., .002, .002), (face, .010, .010)), material="mag")
        sim.add_source((.260, .006, .007), "ey", waveform=jnp.ones_like, amplitude_kind="field")
        sim.add_probe((.260, .0065, .0065), "hx")
        out = sim.forward(n_steps=2, checkpoint=False, skip_preflight=True, subpixel_smoothing=True)
        response = out.time_series[1, 0] / (out.dt / (MU_0 * MM))
        np.testing.assert_allclose(response, expected, atol=3 * np.spacing(np.float32(expected)), rtol=0.)


@pytest.mark.parametrize("transform", ["jvp", "vmap"])
def test_remote_vacuum_trace_keeps_cell_mu_below_unity(transform):
    from rfx.core.yee import MU_0

    def field(mu):
        sim = Simulation(6e9, (.012,) * 3, dx=MM, boundary="pec", snap="declared")
        sim.add_material("host", eps_r=4., mu_r=.25)
        sim.add(Box((.003,) * 3, (.009,) * 3), material="host")
        sim.add_material("remote", mu_r=mu)
        sim.add(Box((0.,) * 3, (.002,) * 3), material="remote")
        sim.add_material("vac", mu_r=1.)
        sim.add(Box((.010,) * 3, (.012,) * 3), material="vac")
        sim.add_source((.006, .006, .009), "ey", waveform=jnp.ones_like, amplitude_kind="field")
        sim.add_probe((.006, .0065, .0085), "hx")
        out = sim.forward(n_steps=2, checkpoint=False, skip_preflight=True, subpixel_smoothing=True)
        return out.time_series[1, 0] / (out.dt / (MU_0 * MM))

    plain = field(1.)
    np.testing.assert_allclose(plain, 4., rtol=1e-6)
    if transform == "jvp":
        result, tangent = jax.jvp(field, (1.,), (0.,))
        assert tangent == 0.
    else:
        result = jax.vmap(field)(jnp.ones(2))
    np.testing.assert_array_equal(result, plain)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("trace", ["jit", "vmap", "jvp", "grad"])
@pytest.mark.parametrize("case,value,subject", [
    ("pmc", .260, "Box.corner_hi.*mag"),
    ("periodic", .014499, "Box.corner_hi.*mag"),
    ("empty", .002499, "Box.corner_hi.*mag"),
    ("mesh", MM, "dz_profile"),
    ("other", .0105, "Box.corner_lo.*air"),
])
def test_magnetic_geometry_refused_at_entry(monkeypatch, entry, trace, case, value, subject):
    def forbidden(*args, **kwargs):
        pytest.fail("grid construction preceded magnetic geometry admission")

    monkeypatch.setattr(Simulation, "_build_grid", forbidden)
    monkeypatch.setattr(Simulation, "_build_nonuniform_grid", forbidden)

    def field(x):
        wall = case if case in ("pmc", "periodic") else "pec"
        length = .260 if case == "pmc" else .012
        profile = jnp.full(12, x) if case == "mesh" else None
        sim = Simulation(.01e9, (length, .006, .006), dx=MM, snap="declared", dz_profile=profile,
                         boundary=dict(x=wall, y="pec", z="pec"))
        sim.add_material("mag", mu_r=1000.)
        start = {"pmc": 0., "periodic": .006}.get(case, .002)
        stop = .0082 if case in ("other", "mesh") else x
        sim.add(Box((start, .001, .001), (stop, .005, .005)), material="mag")
        if case == "other":
            sim.add_material("air", eps_r=1.)
            sim.add(Box((x, .001, .001), (.012, .005, .005)), material="air")
        probe = {"pmc": .260, "periodic": .002}.get(case, .008)
        sim.add_source((probe, .003, .004), "ey", waveform=jnp.ones_like, amplitude_kind="field")
        sim.add_probe((probe, .0035, .0035), "hx")
        return getattr(sim, entry)(n_steps=2, subpixel_smoothing=True).time_series[1, 0]

    x = jnp.float32(value)
    with pytest.raises(RfxUnsupported, match=subject + ".*averaged.*concrete.*subpixel_smoothing=False"):
        if trace == "jvp":
            jax.jvp(field, (x,), (jnp.ones_like(x),))
        elif trace == "vmap":
            jax.vmap(field)(x[None])
        else:
            getattr(jax, trace)(field)(x)


def test_a_low_or_traced_permeability_away_from_the_cut_keeps_its_cells():
    def cells(mu):
        sim = _scene(graded=True)
        sim.add(_slab(6.4), material="matched")
        sim.add_material("remote", eps_r=4., mu_r=mu)
        sim.add(Box((.002, .002, .009), (.005, .005, .011)), material="remote")
        solved = _model(sim)[2]
        return solved.mu_update[0][3, 3, 9], solved.mu_update[1][6, 6, 6]

    remote, averaged = cells(.5)
    assert remote == .5 and averaged == np.float32(1.8)
    (value, still), (slope, zero) = jax.jvp(cells, (jnp.float32(.5),), (jnp.float32(1.),))
    assert (value, still, slope, zero) == (remote, averaged, 1., 0.)


@pytest.mark.parametrize("mu,sphere", [(.5, False), (3., True), (2., False)])
def test_float32_box_face_on_a_mesh_plane(mu, sphere):
    def record(end):
        sim = _scene()
        sim.add_material("core", eps_r=4., mu_r=mu)
        sim.add(Box((.002,) * 3, (end, .010, .010)), material="core")
        if sphere:
            sim.add(Sphere((.0105,) * 3, .0011), material="dielectric")
        return sim.forward(n_steps=32, checkpoint=False, skip_preflight=True,
                           subpixel_smoothing=True).time_series

    np.testing.assert_array_equal(record(np.float32(.008)), record(.008))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@jax.enable_x64()
def test_cut_box_permeability(dtype):
    """The mean is taken once in float64 and rounded, inside a compiled function too."""
    from rfx.geometry.magnetic_smoothing import magnetic_cut, smoothed_mu

    grid = Simulation(25e9, (.008,) * 3, dx=MM, boundary="pec", snap="declared")._build_realized_grid()
    cut = magnetic_cut(grid, [(Box((0., 0., .003), (.008, .008, .0053)), 2.5)])
    cells = (jnp.ones(grid.shape, dtype),) * 3
    plain = np.asarray(smoothed_mu(cut, cells, dtype)[2])
    np.testing.assert_array_equal(jax.jit(lambda c: smoothed_mu(cut, c, dtype)[2])(cells), plain, strict=True)
    np.testing.assert_allclose(plain[4, 4, 5], 1 / (.8 / 2.5 + .2) if dtype == jnp.float64
                               else np.float32(1 / (.8 / 2.5 + .2)), rtol=2 * np.finfo(dtype).eps)


@pytest.mark.parametrize("graded", [False, True])
def test_a_magnetic_piece_drawn_over_another_medium_stays(graded):
    """Iron, an air gap over its end, then iron over the gap: the last piece wins although the first one reaches it."""
    def model(pieces):
        sim = Simulation(freq_max=5e9, domain=(.008,) * 3, dx=MM, boundary="pec",
                         **({"dz_profile": np.full(8, MM)} if graded else {}))
        sim.add_material("iron", mu_r=4.)
        for start, stop, name in pieces:
            sim.add(Box((start, 0., 0.), (stop, .008, .008)), material=name)
        return [np.asarray(m) for m in _model(sim)[2].mu]

    drawn = model(((0., .004, "iron"), (.0023, .0063, "air"), (.004, .008, "iron")))
    plain = model(((0., .0023, "iron"), (.004, .008, "iron")))
    for a, b in zip(drawn, plain):
        assert b.max() > 3.9 and b.min() < 1.5
        np.testing.assert_allclose(a, b, rtol=3e-7)


def test_periodic_magnetic_overhang_at_the_seam():
    from rfx.core.yee import MU_0

    def read(pieces):
        sim = Simulation(1e9, (.008,) * 3, dx=MM, snap="declared", boundary=dict(x="periodic", y="pec", z="pec"))
        sim.add_material("core", mu_r=1000.)
        for lo, hi in pieces:
            sim.add(Box((lo, 0., 0.), (hi, .008, .008)), material="core")
        sim.add_source((.003, .0045, .004), "ey", amplitude_kind="field", waveform=jnp.ones_like)
        sim.add_probe((.0025, .0045, .004), "hz")
        out = sim.forward(n_steps=2, checkpoint=False, skip_preflight=True, subpixel_smoothing=True)
        return -out.time_series[1, 0] * MU_0 * MM / out.dt

    for pieces in [[(.007, .01000001)], [(.007, .008), (0., .00200001)], [(-.001, .00200001)]]:
        np.testing.assert_allclose(read(pieces), 1 / (1 + 999e-5), rtol=3e-7)


def test_tracing_unit_permeability_keeps_the_drawn_electric_face():
    def field(mu):
        sim = Simulation(25e9, (.008,) * 3, dx=MM, boundary="pec", snap="declared")
        sim.add_material("layer", eps_r=10., mu_r=mu)
        sim.add(Box((0., 0., .003), (.008, .008, .0050000015)), material="layer")
        edge = (.0045, .004, .005)
        sim.add_source(edge, "ex", amplitude_kind="current", waveform=jnp.ones_like)
        sim.add_probe(edge, "ex")
        return sim.forward(n_steps=2, checkpoint=False, skip_preflight=True, subpixel_smoothing=True).time_series[0, 0]

    plain = np.float32(field(1.))
    assert plain > 0
    np.testing.assert_allclose(jax.jit(field)(1.), plain, rtol=0., atol=9 * np.spacing(plain))


def test_traced_dielectric_radius_beside_aligned_magnetic_slab():
    from rfx.core.yee import MU_0

    def field(radius):
        sim = Simulation(8e9, (.012,) * 3, dx=MM, boundary="pec", snap="declared")
        sim.add_material("sphere", eps_r=4.)
        sim.add(Sphere((.006, .006, .003), radius), material="sphere")
        sim.add_material("slab", eps_r=2., mu_r=3.)
        sim.add(Box((0., 0., .008), (.012, .012, .010)), material="slab")
        sim.add_source((.0065, .006, .009), "ex", amplitude_kind="field", waveform=jnp.ones_like)
        sim.add_probe((.0065, .006, .0095), "hy")
        out = sim.forward(n_steps=2, checkpoint=False, skip_preflight=True, subpixel_smoothing=True)
        return out.time_series[1, 0] * MU_0 * MM / out.dt

    np.testing.assert_allclose(jax.jit(field)(.0016), 1 / 3, rtol=3e-7)


def test_equal_magnetic_materials_under_different_names():
    mu = 3.708237742770778

    def record(split, lower, upper):
        sim = Simulation(20e9, (.008,) * 3, dx=MM, snap="declared", boundary=dict(x="periodic", y="pec", z="pec"))
        sim.add_material("a", mu_r=lower)
        sim.add_material("b", mu_r=upper)
        sim.add(Box((0., 0., .003), (.008, .008, .0045 if split else .006)), material="a")
        if split:
            sim.add(Box((0., 0., .0045), (.008, .008, .006)), material="b")
        sim.add_source((.004, .004, .002), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.004, .004, .006), "ex")
        return sim.forward(n_steps=160, checkpoint=False, skip_preflight=True, subpixel_smoothing=True).time_series

    whole = np.asarray(record(False, mu, mu))
    np.testing.assert_array_equal(record(True, mu, mu), whole)


@pytest.mark.parametrize("mode", [True, "full_tensor"])
@pytest.mark.parametrize("variant", ["split", "renamed", "traced vacuum"])
def test_a_face_without_magnetic_contrast_keeps_the_cell_rule(variant, mode):
    """An 8 mm slab on mesh planes, drawn with a seam inside a cell or beside a Box of traced vacuum."""
    def mu(variant, vacuum=1.):
        sim = Simulation(freq_max=8e9, domain=(.008,) * 3, dx=MM, snap="declared",
                         boundary=dict(x="periodic", y="pec", z="pec"),
                         dz_profile=np.array([1., 1., .87, 1.13, 1., 1., 1., 1.]) * MM)
        cuts = (.00287, .006) if variant in ("whole", "traced vacuum") else (.00287, .0045, .006)
        for k, (low, high) in enumerate(zip(cuts, cuts[1:])):
            name = f"core{k if variant == 'renamed' else ''}"
            if name not in sim._materials:
                sim.add_material(name, mu_r=1.9124468564987183)
            sim.add(Box((0., 0., low), (.008, .008, high)), material=name)
        if variant == "traced vacuum":
            sim.add_material("air", mu_r=vacuum)
            sim.add(Box((.001,) * 3, (.002,) * 3), material="air")
        return jnp.stack(_model(sim, mode)[2].mu_update)

    got = jax.jit(lambda air: mu(variant, air))(1.) if variant == "traced vacuum" else mu(variant)
    np.testing.assert_array_equal(got, mu("whole"))


@pytest.mark.parametrize("variant", ["halves apart", "two periods on", "three periods back",
                                     "upper half two periods on"])
def test_equivalent_drawings_of_a_cut_box_keep_every_coefficient(variant):
    """Its faces across x cut cells. A second Box stands on mesh planes beside it."""
    def mu(variant):
        sim = Simulation(freq_max=8e9, domain=(.008,) * 3, dx=MM, snap="declared",
                         boundary=dict(x="periodic", y="pec", z="pec"),
                         dz_profile=np.array([1., 1., .87, 1.13, 1., 1., 1., 1.]) * MM)
        sim.add_material("lower", mu_r=1.9124468564987183)
        sim.add_material("upper", mu_r=1.9124468564987183)
        sim.add_material("beside", mu_r=2.5)
        shift = {"two periods on": 16., "three periods back": -24.}.get(variant, 0.)
        beside = ((2., 2., 0.), (6., 6., 2.), "beside")
        moved = shift + 16. * (variant == "upper half two periods on")
        halves = [((2. + shift, 0., 2.87), (6.8 + shift, 4.5, 6.), "lower"),
                  ((2. + moved, 4.5, 2.87), (6.8 + moved, 8., 6.), "upper")]
        pieces = {"halves apart": [halves[0], beside, halves[1]],
                  "upper half two periods on": [halves[0], beside, halves[1]]}.get(variant, [])
        if "half" not in variant and "halves" not in variant:
            pieces += [((2. + shift, 0., 2.87), (6.8 + shift, 8., 6.), "lower"), beside]
        for low, high, name in pieces:
            sim.add(Box(tuple(x * 1e-3 for x in low), tuple(x * 1e-3 for x in high)), material=name)
        return jnp.stack(_model(sim)[2].mu_update)

    whole = mu("whole")
    assert 1. < whole[2, 6, 4, 4] < 1.9
    np.testing.assert_array_equal(mu(variant), whole)


@pytest.mark.parametrize("upper", [3., 2.])
def test_a_seam_as_close_as_the_cell_sampler_asks_keeps_a_sphere(upper):
    """A Sphere leaves the magnetic faces on whole cells, so a seam 4 nm beside a mesh plane is no cut."""
    def field(seam, upper):
        sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared", boundary="pec")
        sim.add_material("ball", eps_r=4.)
        sim.add(Sphere((.006, .006, .003), .0016), material="ball")
        sim.add_material("lower", mu_r=3.)
        sim.add_material("upper", mu_r=upper)
        sim.add(Box((0., 0., .008), (.012, .012, seam)), material="lower")
        sim.add(Box((0., 0., seam), (.012, .012, .010)), material="upper")
        sim.add_source((.0065, .006, .009), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.0065, .006, .0095), "hy")
        return sim.forward(n_steps=20, skip_preflight=True, subpixel_smoothing=True).time_series

    want = np.asarray(field(.009, upper))
    assert np.any(want)
    np.testing.assert_array_equal(field(.009000004, upper), want)
    traced = np.asarray(jax.jit(lambda mu: field(.009000004, mu))(upper))
    np.testing.assert_allclose(traced, want, rtol=0., atol=9 * np.spacing(np.abs(want).max()))


def test_sphere_before_an_aligned_magnetic_slab_in_two_pieces():
    """The seam lies 4 nm beside a mesh plane, where no permeability changes."""
    def field(*cuts):
        sim = Simulation(freq_max=8e9, domain=(.012,) * 3, dx=MM, snap="declared", boundary="pec")
        sim.add_material("ball", eps_r=4.)
        sim.add(Sphere((.006, .006, .003), .0016), material="ball")
        for k, (low, high) in enumerate(zip(cuts, cuts[1:])):
            sim.add_material(f"core{k}", mu_r=3.)
            sim.add(Box((0., 0., low), (.012, .012, high)), material=f"core{k}")
        sim.add_source((.0065, .006, .009), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.0065, .006, .0095), "hy")
        return sim.forward(n_steps=20, skip_preflight=True, subpixel_smoothing=True).time_series

    whole = field(.008, .010)
    assert np.any(whole)
    np.testing.assert_array_equal(field(.008, .009000004, .010), whole)


@pytest.mark.parametrize("gap", [1e-9, 4e-9])
@pytest.mark.parametrize("pieces", [1, 2])
def test_a_slit_at_the_seam_is_one_face_below_the_band(gap, pieces):
    """A vacuum that spans the period but for a slit, whole or in two pieces, leaves the same permeability."""
    from rfx.geometry._smoothing_refusal import admitted_magnetic_cut
    from rfx.geometry.magnetic_smoothing import smoothed_mu
    from rfx.geometry.smoothing import smoothed_shape_pairs

    side = 8 * MM
    sim = Simulation(8e9, (side,) * 3, dx=MM, snap="declared", boundary=dict(x="periodic", y="pec", z="pec"))
    sim.add_material("mag", mu_r=1000.)
    sim.add(Box((0.,) * 3, (side,) * 3), material="mag")
    ends = (.00225, .01025 - gap) if pieces == 1 else (.00225, .006, .01025 - gap)
    for low, high in zip(ends, ends[1:]):
        sim.add(Box((low, 0., 0.), (high, side, side)), material="air")
    grid = sim._build_realized_grid()
    cut = admitted_magnetic_cut(sim, grid, smoothed_shape_pairs(sim, grid)[0], True, False, None)
    if gap < 3 * 2.**-22 * side:
        assert cut is None
        return
    mean = np.asarray(smoothed_mu(cut, (jnp.ones(grid.shape),) * 3, jnp.float32)[2])[2, 4, 4]
    np.testing.assert_allclose(mean, 1. + 999. * gap / MM, rtol=2e-7)


@pytest.mark.parametrize("low", [2.25, 2.4999985])
def test_boxes_elsewhere_do_not_close_a_thin_layer(low):
    """A 6 nm layer keeps its permeability, also at a cell centre, however the boxes away from it are divided."""
    from rfx.geometry._smoothing_refusal import admitted_magnetic_cut
    from rfx.geometry.magnetic_smoothing import smoothed_mu
    from rfx.geometry.smoothing import smoothed_shape_pairs

    def values(split):
        sim = Simulation(8e9, (8 * MM,) * 3, dx=MM, snap="declared", boundary="pec")
        sim.add_material("mag", mu_r=1000.)

        def paint(x0, x1, y0, y1, material="air"):
            sim.add(Box((x0 * MM, y0 * MM, 0.), (x1 * MM, y1 * MM, 8 * MM)), material=material)

        paint(0, 8, 0, 8, "mag")
        paint(0, low, 3, 8)
        paint(low + 6e-6, 8, 3, 8)
        for row in range(3):
            ends = (0, low + 1.5e-6 * (row + 1), 8) if split else (0, 8)
            for x0, x1 in zip(ends, ends[1:]):
                paint(x0, x1, row, row + 1)
        grid = sim._build_realized_grid()
        cut = admitted_magnetic_cut(sim, grid, smoothed_shape_pairs(sim, grid)[0], True, False, None)
        return np.asarray(smoothed_mu(cut, (jnp.ones(grid.shape),) * 3, jnp.float32))

    whole = values(False)
    np.testing.assert_array_equal(values(True), whole)
    np.testing.assert_allclose(whole[2][2, 5, 4], 1. + 999. * 6e-6, rtol=2e-6)
