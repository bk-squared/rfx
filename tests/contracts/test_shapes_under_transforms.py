"""Shape sizes and the metal mask: values under jit and vmap, no derivative, refusals by name."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, PolylineWire, Simulation, Sphere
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


def solve(shape=None, entry="forward", graded=False, **overrides):
    widths = {"dx_profile": np.r_[np.ones(7), 1.1, 0.9, np.ones(7)] * MM} if graded else {}
    sim = Simulation(domain=(16 * MM, 12 * MM, 12 * MM), dx=MM, freq_max=15e9, boundary="cpml", cpml_layers=2,
                     snap="declared", **widths)
    sim.add_source((4 * MM, 6 * MM, 5 * MM), "ez", waveform=GaussianPulse(f0=8e9, bandwidth=1.0), amplitude_kind="field")
    sim.add_probe((13 * MM, 6 * MM, 5 * MM), "ez")
    if shape is not None:
        sim.add_material("m", eps_r=4.0)
        sim.add(shape, material="m")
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
