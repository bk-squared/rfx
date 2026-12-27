"""Shape sizes and the metal mask: values under jit and vmap, no derivative, refusals by name."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CurvedPatch, Cylinder, GaussianPulse, Grid, PolylineWire, Simulation, Sphere, Via
from rfx._traced_inputs import TracedStaticInput
from rfx.errors import RfxUnsupported
from rfx.geometry.rasterize_grid import TracedShapeDimensionError

MM = 1e-3
CENTRE = (9 * MM, 6 * MM, 5 * MM)
SIZES = {
    "cylinder centre": ((9.2 * MM, 10.2 * MM), lambda v: Cylinder((v, 6 * MM, 5 * MM), 2.2 * MM, 3 * MM)),
    "cylinder height": ((3.3 * MM, 5.3 * MM), lambda v: Cylinder(CENTRE, 2.2 * MM, v)),
    "sphere centre": ((9.2 * MM, 10.2 * MM), lambda v: Sphere((v, 6 * MM, 5 * MM), 2.3 * MM)),
    "wire radius": ((1.2 * MM, 2.2 * MM), lambda v: PolylineWire(((7 * MM, 6 * MM, 5 * MM), (11 * MM, 6 * MM, 5 * MM)), v)),
}


def solve(shape=None, entry="forward", graded=False, material="m", **overrides):
    widths = {"dx_profile": np.r_[np.ones(7), 1.1, 0.9, np.ones(7)] * MM} if graded else {}
    sim = Simulation(domain=(16 * MM, 12 * MM, 12 * MM), dx=MM, freq_max=15e9, boundary="cpml", cpml_layers=2,
                     snap="declared", **widths)
    sim.add_source((4 * MM, 6 * MM, 5 * MM), "ez", waveform=GaussianPulse(f0=8e9, bandwidth=1.0), amplitude_kind="field")
    sim.add_probe((13 * MM, 6 * MM, 5 * MM), "ez")
    if shape is not None:
        sim.add_material("m", eps_r=4.0)
        sim.add(shape, material=material)
    return jnp.asarray(getattr(sim, entry)(n_steps=60, skip_preflight=True, **overrides).time_series)


def same_values(run, points):
    plain = [run(p) for p in points]
    peak = max(jnp.max(jnp.abs(p)) for p in plain)
    assert jnp.max(jnp.abs(plain[0] - plain[1])) > 1e-3 * peak
    bar = 9 * np.finfo(np.float32).eps * peak
    assert jnp.max(jnp.abs(jax.jit(run)(points[0]) - plain[0])) <= bar
    assert jnp.max(jnp.abs(jax.vmap(run)(jnp.asarray(points)) - jnp.stack(plain))) <= bar


@pytest.mark.parametrize("name", SIZES)
def test_a_shape_size_keeps_its_value(name):
    points, shape = SIZES[name]
    same_values(lambda v: solve(shape(v)), points)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("name", SIZES)
def test_a_shape_size_has_no_derivative(name, entry):
    points, shape = SIZES[name]
    with pytest.raises(RfxUnsupported, match="declared shape dimension"):
        jax.grad(lambda v: jnp.sum(solve(shape(v), entry) ** 2))(points[0])


@pytest.mark.parametrize("side", ["corner_lo", "corner_hi"])
@pytest.mark.parametrize("transform,error,words", [
    (jax.grad, RfxUnsupported, "declared shape dimension"),
    (jax.jit, TracedShapeDimensionError, "Box with a traced extent"),
])
def test_a_box_corner_is_refused(side, transform, error, words):
    corners = dict(corner_lo=(6 * MM, 4 * MM, 4 * MM), corner_hi=(12 * MM, 8 * MM, 6 * MM))

    def run(value):
        return jnp.sum(solve(Box(**{**corners, side: (value, *corners[side][1:])})) ** 2)

    with pytest.raises(error, match=words):
        transform(run)(corners[side][0])


def metal(value, graded=False):
    shape = (21, 17, 17)
    return solve(graded=graded, pec_mask_override=jnp.zeros(shape).at[8:12, 6:10, 6:9].set(value))


def test_a_metal_mask_keeps_its_value():
    same_values(metal, (1.0, 0.0))


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_metal_mask_has_no_derivative(graded, compiled):
    def loss(value):
        return jnp.sum(metal(value, graded) ** 2)

    with pytest.raises(RfxUnsupported, match=r"pec_mask_override=.*pec_occupancy_override"):
        jax.grad(jax.jit(loss) if compiled else loss)(1.0)


def test_another_derivative_passes_beside_a_traced_mask():
    def loss(mask, eps):
        return jnp.sum(solve(pec_mask_override=mask, eps_override=jnp.full((21, 17, 17), eps)) ** 2)

    mask = jnp.zeros((21, 17, 17)).at[8:12, 6:10, 6:9].set(1.0)
    expected = jax.grad(loss, argnums=1)(mask, 1.5)
    assert abs(expected) > 0
    np.testing.assert_allclose(jax.grad(jax.jit(loss), argnums=1)(mask, 1.5), expected, rtol=1e-4)
    _, along = jax.jvp(loss, (mask, 1.5), (jnp.zeros_like(mask), 1.0))
    np.testing.assert_allclose(along, expected, rtol=1e-4)


def test_a_number_mask_beside_a_metal_body():
    body = Box((2 * MM, 2 * MM, 9 * MM), (6 * MM, 6 * MM, 11 * MM))

    def run(value, dtype=float):
        mask = jnp.zeros((21, 17, 17), dtype).at[8:12, 6:10, 6:9].set(value)
        return solve(body, material="pec", pec_mask_override=mask)

    expected = run(True, bool)
    np.testing.assert_array_equal(run(1.0), expected)
    np.testing.assert_array_equal(jax.vmap(run)(jnp.ones(2))[0], expected)
    assert jnp.max(jnp.abs(run(0.0) - expected)) > 1e-3 * jnp.max(jnp.abs(expected))


VIA = dict(center=(6.0, 6.0), drill_radius=1.0, pad_radius=2.0, layers=[(3.0, 7.0)])
PATCH = dict(center=(9.0, 6.0, 5.0), length=4.0, width=3.0, radius=20.0)


@pytest.mark.parametrize("name,point,build", [
    ("drill radius", 1.0, lambda v: [box for box, _ in Via(**{**VIA, "drill_radius": v}).to_shapes()]),
    ("pad radius", 2.0, lambda v: [box for box, _ in Via(**{**VIA, "pad_radius": v}).to_shapes()]),
    ("via centre", 6.0, lambda v: [box for box, _ in Via(**{**VIA, "center": (v, 6.0)}).to_shapes()]),
    ("patch width", 3.0, lambda v: CurvedPatch(**{**PATCH, "width": v}).to_staircase(1.0)),
    ("patch centre", 9.0, lambda v: CurvedPatch(**{**PATCH, "center": (v, 6.0, 5.0)}).to_staircase(1.0)),
])
def test_the_boxes_of_a_shape_keep_their_derivative(name, point, build):
    def total(value):
        return sum(jnp.sum(jnp.asarray(box.corner_lo) ** 2 + jnp.asarray(box.corner_hi) ** 2) for box in build(value))

    slope = (total(point + 0.125) - total(point - 0.125)) / 0.25
    np.testing.assert_allclose(jax.grad(total)(point), slope, rtol=1e-4)


@pytest.mark.parametrize("call,words", [
    (lambda v: Via(**{**VIA, "drill_radius": v}), r"Via\(drill_radius="),
    (lambda v: Grid(freq_max=10e9, domain=(12 * MM,) * 3, dx=v), r"Grid\(dx="),
    (lambda v: Grid(freq_max=10e9 * v, domain=(12 * MM,) * 3), r"Grid\(freq_max="),
])
def test_a_compiled_size_the_host_needs_is_named(call, words):
    def run(value):
        call(value)
        return value

    with pytest.raises(TracedStaticInput, match=words):
        jax.jit(run)(1.0)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_a_compiled_mesh_needs_the_step_count(entry):
    def run(width):
        widths = jnp.stack([jnp.asarray(w) for w in [MM] * 7 + [width, 2 * MM - width] + [MM] * 7])
        sim = Simulation(domain=(16 * MM, 12 * MM, 12 * MM), freq_max=15e9, dx=MM, dx_profile=widths, cpml_layers=2)
        sim.add_probe((13 * MM, 6 * MM, 5 * MM), "ez")
        return getattr(sim, entry)(skip_preflight=True).time_series

    with pytest.raises(TracedStaticInput, match="Pass n_steps="):
        jax.jit(run)(1.1 * MM)


@pytest.mark.parametrize("cell", [1.0 * MM, 1.01 * MM])
def test_the_time_step_of_a_grid_follows_its_cell(cell):
    def step(dx):
        return Grid(freq_max=10e9, domain=(12 * MM,) * 3, dx=dx, cpml_layers=4).dt

    np.testing.assert_allclose(jax.grad(step)(cell), step(cell) / cell, rtol=1e-6)


@pytest.mark.parametrize("call,words", [
    (lambda v: Via(**{**VIA, "layers": [(v, 7.0)]}), r"Via\(layers="),
    (lambda v: CurvedPatch(**{**PATCH, "length": 4 * v}), r"CurvedPatch\(length="),
    (lambda v: CurvedPatch(**{**PATCH, "radius": 20 * v}), r"CurvedPatch\(radius="),
    (lambda v: Grid(freq_max=10e9, domain=(12 * MM * v, 12 * MM, 12 * MM), dx=MM), r"Grid\(domain="),
])
@pytest.mark.parametrize("transform", [jax.grad, jax.jit])
def test_a_size_that_sets_a_count_is_named(call, words, transform):
    def run(value):
        call(value)
        return value

    with pytest.raises(TracedStaticInput, match=words):
        transform(run)(1.0)
