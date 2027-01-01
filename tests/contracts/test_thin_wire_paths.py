"""A wire on the slab boundary has the same fields on every Yee path."""

import numpy as np
import pytest

from rfx import GaussianPulse, PolylineWire, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests.admission import forbid_steps, solve


def _wire(graded=False, image=None, radius=.00005):
    boundary = "pec"
    x, length = .006, .012
    if image == "pmc":
        boundary = BoundarySpec(x=Boundary("pmc", "pec"), y="pec", z="pec")
        x, length = 0., .006
    elif image in ("periodic", "translated"):
        boundary = BoundarySpec(x="periodic", y="pec", z="pec")
        if image == "periodic":
            x = 0.
    profiles = {"dz_profile": np.full(12, .001)} if graded else {}
    sim = Simulation(30e9, (length, .012, .012), dx=.001, boundary=boundary, **profiles)
    sim.add(PolylineWire(((x, .006, .002), (x, .006, .009)), radius), material="pec")
    sim.add_source((x, .004, .006), "ez", waveform=GaussianPulse(40e9, .9))
    sim.add_probe((x, .006, .009), "ez")
    sim.add_probe((x+.001, .006, .006), "ez")
    return sim


def _trace(sim, entry):
    return np.asarray(solve(sim, entry, n_steps=64).time_series)


def _equal(fields, reference):
    peak = abs(reference).max()
    assert peak > 0
    assert abs(fields - reference).max() <= 9 * np.spacing(np.float32(peak))


def test_fields_across_paths():
    reference = _trace(_wire(), "Ru")
    for entry in ("Fu", "Rg", "Fg", "R2u", "F2u", "R2g", "F2g"):
        _equal(_trace(_wire(entry.endswith("g")), entry), reference)


@pytest.mark.parametrize("image,full", [("pmc", None), ("periodic", "translated")])
def test_image(image, full):
    _equal(_trace(_wire(image=image), "Ru"), _trace(_wire(image=full), "Ru"))


@pytest.mark.parametrize("path", [
    ((.005, .005, 0.), (.005, .005, .005)), ((.001, .001, .001), (.001, .001, .009)),
    ((.002, .005, .002), (.003, .005, .002), (.003, .005, .003), (.004, .005, .003),
     (.004, .005, .004), (.005, .005, .004), (.005, .005, .005), (.006, .005, .005))])
@pytest.mark.parametrize("ratio", [.005, .1985, (.005, .1985)])
def test_closed_box_energy(monkeypatch, ratio, path):
    import rfx.stepping.uniform_loop as loop

    original = loop.make_decay_stop
    samples = []

    def record(*args, **kwargs):
        rule, measure = original(*args, **kwargs)

        def read(carry, count):
            energy = measure(carry, count)
            if count >= rule.n_end:
                samples.append((count, float(energy)))
            return energy
        return rule, read

    monkeypatch.setattr(loop, "make_decay_stop", record)
    sim = Simulation(30e9, (.010,) * 3, dx=.001, boundary="pec")
    if isinstance(ratio, tuple):
        middle = tuple(round((a + b)/2 + 1e-9, 3) for a, b in zip(*path[-2:])) if len(path) == 2 else path[-2]
        sim.add(PolylineWire((*path[:-1], middle) if len(path) == 2 else path[:-1], ratio[0]*.001), material="pec")
        sim.add(PolylineWire((middle, path[-1]), ratio[1]*.001), material="pec")
    else:
        sim.add(PolylineWire(path, ratio*.001), material="pec")
    sim.add_source((.005, .005, .006), "ez", waveform=GaussianPulse(40e9, .9))
    sim.add_probe((.005, .005, .005), "ez")
    sim.run(until_decay=1e-6, decay_max_steps=20000, decay_check_interval=250,
            skip_preflight=True, compute_s_params=False)
    assert samples[-1][0] == 20000
    energy = np.asarray(samples)[:, 1]
    assert energy.min() > 0 and energy.max() < 1.01 * energy.min()


@pytest.mark.parametrize("feature", ["ADI", "fourth-order", "subgridding", "conformal"])
def test_unsupported_update(feature, monkeypatch):
    forbid_steps(monkeypatch)
    sim = _wire()
    if feature == "ADI":
        sim._solver = "adi"
    elif feature == "fourth-order":
        sim._stencil_order = 4
    elif feature == "subgridding":
        sim.add_refinement(z_range=(.002, .009), ratio=2)
    with pytest.raises((ValueError, NotImplementedError), match="PolylineWire radius.*" + feature):
        solve(sim, "Ru", conformal_pec=feature == "conformal")


@pytest.mark.parametrize("graded", [False, True])
def test_static_wire_in_traced_medium(graded):
    import jax
    import jax.numpy as jnp

    sim = _wire(graded)
    shape = sim._build_realized_grid().shape

    def fields(eps):
        return sim.forward(n_steps=7, eps_override=jnp.full(shape, eps), skip_preflight=True).time_series

    _equal(np.asarray(jax.jit(fields)(1.5)), np.asarray(fields(1.5)))


def test_coupled_edge(monkeypatch):
    forbid_steps(monkeypatch)
    from rfx import Sphere

    sim = _wire()
    sim.add_material("host", eps_r=2.)
    sim.add(Sphere((.007, .006, .006), .0012), material="host")
    with pytest.raises(NotImplementedError, match="PolylineWire radius.*coupled full_tensor"):
        solve(sim, "Ru", subpixel_smoothing="full_tensor")


@pytest.mark.parametrize("mode", [True, "kottke_pec", "full_tensor"])
def test_homogeneous_smoothing(mode):
    from rfx import Box

    sim = _wire()
    sim.add_material("host", eps_r=2.)
    sim.add(Box((0.,)*3, (.012,)*3), material="host")
    reference = _trace(sim, "Ru")
    result = solve(sim, "Ru", n_steps=64, subpixel_smoothing=mode)
    _equal(np.asarray(result.time_series), reference)


@pytest.mark.parametrize("mode", [True, "kottke_pec"])
def test_checks_read_the_medium_without_its_loads(monkeypatch, mode):
    """A wire's radius and a capacitor of 1 nF stand in the update of the edges, not in the medium around them."""
    from rfx import Box
    from rfx.model import pole_stability
    from rfx.model.volume_medium import smoothed_volume

    read, judge = [], pole_stability.refuse_subluminal_cells

    def look(materials, grid, *args, **kwargs):
        read.append([np.asarray(e)[1:-1, 1:-1, 1:-1] for e in smoothed_volume(materials).eps])
        return judge(materials, grid, *args, **kwargs)

    monkeypatch.setattr(pole_stability, "refuse_subluminal_cells", look)
    sim = _wire()
    sim.add_material("host", eps_r=2.)
    sim.add(Box((0.,)*3, (.012,)*3), material="host")
    sim.add_lumped_rlc((.003, .003, .006), "ez", C=1e-9, topology="parallel")
    solve(sim, "Ru", n_steps=2, subpixel_smoothing=mode)
    assert read
    np.testing.assert_allclose(read[-1], 2., rtol=1e-6)


def test_pin_on_periodic_seam():
    def response(x):
        sim = Simulation(30e9, (.012,)*3, dx=.001, boundary=BoundarySpec(x="periodic", y="pec", z="pec"))
        for lo, hi in ((.002, .006), (.007, .010)):
            sim.add(PolylineWire(((x, .006, lo), (x, .006, hi)), .00005), material="pec")
        sim.add_port((x, .006, .006), "ez", impedance=50., waveform=GaussianPulse(20e9, .9),
                     extent=.001, radius=.00005)
        return np.asarray(solve(sim, "Su", n_steps=64).s_params)

    _equal(response(0.), response(.006))


@pytest.mark.parametrize("entry", ["Ru", "Fu", "Rg", "Fg"])
def test_wire_in_magnetic_sphere(entry):
    from jax import numpy as jnp
    from rfx import Sphere
    from rfx.core.yee import MU_0

    def scene(end):
        profile = np.array([.9, 1.1] + [1.] * 10) * .001 if entry.endswith("g") else None
        sim = Simulation(40e9, (.012,) * 3, dx=.001, boundary="pec", dz_profile=profile)
        sim.add_material("core", eps_r=4., mu_r=4.)
        sim.add(Sphere((.006,) * 3, .005), material="core")
        sim.add(PolylineWire(((.006, .006, .004), (.006, .006, end)), 50e-6), material="pec")
        sim.add_probe((.006, .0065, .0065), "hx")
        return sim

    sim = scene(.008)
    sim.add_source((.006, .0065, .006), "ey", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
    factor = 1 + 2 / np.pi * np.log(np.exp(-np.euler_gamma) * .001 / (np.sqrt(8) * 50e-6))
    expected = -sim._build_realized_grid().dt / (MU_0 * .001 * 4 * factor)
    from rfx.errors import RfxUnsupported
    with pytest.raises(RfxUnsupported, match="Sphere.*core.*subpixel_smoothing=False"):
        solve(sim, entry, subpixel_smoothing=True)
    result = solve(sim, entry, subpixel_smoothing=False)
    np.testing.assert_allclose(result.time_series[1, 0], expected, rtol=2e-6)
    sim = scene(.007)
    sim.add_port((.006, .006, .007), "ez", extent=.001, radius=50e-6)
    assert np.isfinite(solve(sim, entry, subpixel_smoothing=False, n_steps=12).time_series).all()


@pytest.mark.parametrize("entry", ["Ru", "Fu"])
def test_wire_courant_with_remote_magnetic_cut(entry):
    import jax
    import jax.numpy as jnp
    from rfx import Box
    from rfx.errors import RfxUnsupported

    def record(mu, face=.0072):
        sim = Simulation(40e9, (.012,) * 3, dx=.001, boundary="pec")
        sim.add_material("core", mu_r=mu)
        sim.add(Box((face, .001, .001), (.011,) * 3), material="core")
        sim.add(PolylineWire(((.004, .004, .002), (.004, .004, .010)), 50e-6), material="pec")
        pos = (.004, .0045, .004)
        sim.add_source(pos, "ey", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
        sim.add_probe(pos, "ey")
        return solve(sim, entry, n_steps=16, subpixel_smoothing=True).time_series

    assert np.isfinite(record(4.)).all()
    with pytest.raises(RfxUnsupported, match="mu_r of Box 'core' is traced"):
        jax.jvp(record, (jnp.float32(4.),), (jnp.float32(0.),))
    primal, tangent = jax.jvp(lambda mu: record(mu, .007), (jnp.float32(4.),), (jnp.float32(0.),))
    _equal(primal, record(4., .007))
    np.testing.assert_array_equal(tangent, 0.)
