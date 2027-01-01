"""Traced material conductivity follows the concrete full-tensor edge fill."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation, Sphere
from rfx.errors import RfxUnsupported
from rfx.model.materials import with_components
from rfx.model.tensor_operands import TensorOperands
from rfx.stepping import prepared
from tests._lossy_edge_scenes import cells_of, fixed_dielectrics


OPTIONS = dict(subpixel_smoothing="full_tensor", skip_preflight=True)
STEPS = 104


def slab(graded, sigma, *, depth=0.00375, cylinder=False):
    """Place the lossy face three quarters along the probe edge or on its end node."""
    profile = np.array([1, 1, 1, 1, 1.25, 1, 1, 0.75]) * 1e-3
    sim = Simulation(freq_max=10e9, domain=(0.008,) * 3, dx=0.001, boundary="pec",
                     **({"dz_profile": profile} if graded else {}))
    sim.add_material("lower", eps_r=4., sigma=sigma)
    shape = (Cylinder((0.004, 0.004, depth / 2), 0.003, depth, axis="z")
             if cylinder else Box((0., 0., 0.), (0.008, 0.008, depth)))
    sim.add(shape, material="lower")
    point = (0.004, 0.004, 0.003)
    sim.add_source(point, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=0.8),
                   amplitude_kind="current")
    sim.add_probe(point, "ez")
    return sim


@pytest.fixture
def run_edges(monkeypatch):
    """Read the concrete operands after the volume and edge loads are attached."""
    records = []
    advance = prepared.advance

    def read(product, *args, **kwargs):
        components = product.materials.components
        records.append((components.sigma_update, components.tensor.eps))
        return advance(product, *args, **kwargs)

    def reference(sim):
        sim.run(n_steps=1, **OPTIONS)
        return records.pop()

    monkeypatch.setattr(prepared, "advance", read)
    return reference


def operands(sim, cells):
    """The volume conductivity and permittivity of the edges, as the solve attaches them."""
    grid = sim._build_realized_grid()
    edges = fixed_dielectrics(sim, grid, cells, "full_tensor")
    c = with_components(cells, grid, periodic=(False,) * 3, tensor=TensorOperands.of(edges)).components
    return c.sigma, c.tensor.eps


def traced_operands(scene):
    cells = cells_of(scene)
    return lambda value: operands(scene(value), cells(value))


def within_peak(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert np.isfinite(expected).all() and np.isfinite(actual).all()
    atol = 9 * np.spacing(np.float32(np.max(np.abs(expected))))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def compare_edges(actual, expected):
    for got, reference in zip(actual, expected, strict=True):
        for component, target in zip(got, reference, strict=True):
            within_peak(component, target)


def ball(sigma):
    sim = Simulation(freq_max=10e9, domain=(0.008,) * 3, dx=0.001, boundary="pec")
    sim.add_material("ball", eps_r=4., sigma=sigma)
    sim.add(Sphere((0.0041, 0.0039, 0.0043), 0.0026), material="ball")
    sim.add_source((0.001, 0.002, 0.003), "ez", waveform=GaussianPulse(f0=5e9, bandwidth=0.8),
                   amplitude_kind="current")
    sim.add_probe((0.004, 0.004, 0.003), "ez")
    return sim


def stack(lower, upper, *, inset, gap=0.):
    """Two Boxes of one permittivity, filling the domain or inset from its walls."""
    lo, hi, top = (0.002, 0.006, 0.0075) if inset else (0., 0.008, 0.008)
    sim = Simulation(freq_max=10e9, domain=(0.008,) * 3, dx=0.001, boundary="pec")
    sim.add_material("lower", eps_r=4., sigma=lower)
    sim.add_material("upper", eps_r=4., sigma=upper)
    sim.add(Box((lo, lo, 0.), (hi, hi, 0.00375)), material="lower")
    sim.add(Box((lo, lo, 0.00375 + gap), (hi, hi, top)), material="upper")
    point = (0.004, 0.004, 0.003)
    sim.add_source(point, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=0.8),
                   amplitude_kind="current")
    sim.add_probe(point, "ez")
    return sim


@pytest.mark.parametrize("sigma", [0.0025, 0.25, 25.])
@pytest.mark.parametrize("scene", [
    pytest.param(lambda s: slab(False, s), id="uniform-off-node"),
    pytest.param(lambda s: slab(False, s, depth=0.004), id="uniform-on-node"),
    pytest.param(lambda s: slab(True, s), id="graded-off-node"),
    pytest.param(lambda s: slab(True, s, depth=0.004), id="graded-on-node"),
    pytest.param(lambda s: slab(False, s, cylinder=True), id="cylinder"),
    pytest.param(ball, id="sphere"),
    pytest.param(lambda s: slab(False, s, depth=0.008), id="filled-box"),
    pytest.param(lambda s: stack(s, s, inset=False), id="filled-two-boxes"),
    pytest.param(lambda s: stack(s, s, inset=True), id="inset-two-boxes"),
    pytest.param(lambda s: stack(s, 1.5, inset=True, gap=0.0015), id="two-lossy-bodies"),
])
def test_edge_operands(scene, sigma, run_edges):
    """Loss tangents 0.002 to 22, plain, jitted and batched, against the concrete run."""
    values = jnp.array([sigma, 0.75 * sigma], dtype=jnp.float32)
    references = [run_edges(scene(float(value))) for value in values]

    build = traced_operands(scene)
    compare_edges(build(sigma), references[0])
    compare_edges(jax.jit(build)(values[0]), references[0])
    batch = jax.vmap(build)(values)
    for i, reference in enumerate(references):
        compare_edges(jax.tree.map(lambda a: a[i], batch), reference)


@pytest.mark.parametrize("sigma", [0.0025, 0.25, 25.])
def test_edge_derivative(sigma):
    """Forward and reverse derivatives of a curved face against a central difference."""
    def total(value):
        loss, eps = operands(ball(value), cells(value))
        return sum(jnp.sum(jnp.sin(3. * s / sigma) + 0.1 * e**2) for s, e in zip(loss, eps))

    with jax.enable_x64():
        cells = cells_of(ball)
        h = 1e-3 * sigma
        difference = (total(sigma + h) - total(sigma - h)) / (2 * h)
        _, forward = jax.jvp(total, (sigma,), (1.,))
        assert float(forward) == pytest.approx(float(difference), rel=1e-3)
        assert float(jax.grad(total)(sigma)) == pytest.approx(float(forward), rel=1e-6)


def test_zero_conductivity(run_edges):
    traced = jax.jit(traced_operands(lambda s: slab(False, s)))(0.)
    compare_edges(traced, run_edges(slab(False, 0.)))


def test_two_traced_losses_in_one_edge_are_refused():
    with pytest.raises(RfxUnsupported, match="another lossy material inside one mesh edge"):
        jax.jit(traced_operands(lambda s: stack(s, 0.125, inset=True)))(0.25)


def test_two_lossy_bodies_across_slabs(monkeypatch, run_edges):
    """The concrete upper body keeps its loss when the lower one is traced."""
    from rfx.geometry import _smoothing_slabs

    reference = run_edges(stack(0.2, 0.125, inset=True, gap=0.0015))
    monkeypatch.setattr(_smoothing_slabs, "slab_width", lambda shape: 3)
    traced = jax.jit(traced_operands(lambda s: stack(s, 0.125, inset=True, gap=0.0015)))(0.2)
    compare_edges(traced, reference)


def test_traced_conductivity_needs_fixed_geometry():
    def solve(depth, sigma):
        sim = slab(False, sigma, depth=depth, cylinder=True)
        return sim.forward(n_steps=1, **OPTIONS).time_series

    with pytest.raises(RfxUnsupported, match="traced conductivity .*traced shape coordinate"):
        jax.jit(solve)(0.00375, 0.25)


@pytest.mark.parametrize("override", [False, True])
def test_hidden_conductivity_explains_transform_and_smoothing_together(override):
    def solve(sigma):
        sim = slab(False, 0.25 if override else sigma)
        values = {"sigma_override": jnp.full((9, 9, 9), sigma)} if override else {}
        return sim.forward(n_steps=1, **OPTIONS, **values).time_series

    with pytest.raises(RfxUnsupported, match="full_tensor.*eager jax.jvp.*jax.jit.*sigma_override=.*without full_tensor"):
        jax.jit(solve)(0.25)


def probe(graded, sigma):
    return slab(graded, sigma).forward(n_steps=STEPS, **OPTIONS).time_series


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_probe_record(graded):
    def energy(sigma):
        record = probe(graded, sigma)
        return jnp.sum(jnp.square(record)), record

    reference = slab(graded, 0.25).run(n_steps=STEPS, **OPTIONS).time_series
    assert np.max(np.abs(reference)) > 0
    _, traced = jax.grad(energy, has_aux=True)(0.25)
    within_peak(traced, reference)


def test_probe_energy_gradient():
    """Check differentiation of the solve against two concrete solves on a weakly lossy record.

    One percent of sigma changes the energy by 3e-4, so a step that small reads
    float32 rounding (0.3 %). In float64 the two agree within 2e-4 for steps from 1 % to 20 %.
    """
    def energy(sigma):
        return jnp.sum(jnp.square(probe(False, sigma)))

    sigma = 0.025
    assert float(energy(sigma)) >= 0.9 * float(energy(0.))
    h = 0.2 * sigma
    derivative = float(jax.grad(energy)(sigma))
    difference = (float(energy(sigma + h)) - float(energy(sigma - h))) / (2 * h)
    assert np.isfinite(difference) and difference != 0
    assert derivative == pytest.approx(difference, rel=1e-3, abs=0.)
