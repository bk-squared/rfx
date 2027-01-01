"""Numbers under JAX transforms that must equal the plain call: absorber profile, exported holes, snapshot times."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import Box, Grid, PolylineWire, Simulation, Sphere, make_nonuniform_grid, snapshot_axes
from rfx._internal._uniform_specs import SnapshotSpec
from rfx._traced_inputs import NonDifferentiableEntry
from rfx.boundaries.cpml import init_cpml
from rfx.core.yee import EPS_0

MM = 1e-3
WIDTHS = np.array([1.0, 1.0, 1.0, 0.9, 0.8, 0.65, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0]) * MM
CHANGE = np.array([0.0, 0.0, 0.0, 0.2, -0.3, 0.4, 0.1, -0.2, 0.3, 0.0, 0.0, 0.0])


def uniform(name, value):
    grid = Grid(freq_max=10e9, domain=(12 * MM,) * 3, dx=MM, kappa_max=2.0)
    setattr(grid, name, value)
    return grid


def graded(name, value):
    return make_nonuniform_grid((10 * MM, 10 * MM), WIDTHS, MM, 3)._replace(**{name: value})


def profile(grid):
    params = init_cpml(grid)[0]
    return jnp.concatenate([jnp.ravel(getattr(face, name)) for face in (params.x_lo, params.magnetic.z_hi)
                            for name in ("b", "c", "kappa")])


ABSORBERS = {
    "stretch 0": (uniform, "kappa_max", 0.0),
    "stretch 1": (uniform, "kappa_max", 1.0),
    "stretch 5": (uniform, "kappa_max", 5.0),
    "band 0.5 GHz": (uniform, "freq_max", 0.5e9),
    "band 1 GHz": (uniform, "freq_max", 1e9),
    "band 10 GHz": (uniform, "freq_max", 10e9),
    "graded band 0.5 GHz": (graded, "freq_max", 0.5e9),
    "graded band 10 GHz": (graded, "freq_max", 10e9),
}
FLAT = ("stretch 0", "band 1 GHz", "band 10 GHz", "graded band 10 GHz")


@pytest.mark.parametrize("case", ABSORBERS)
def test_the_absorber_follows_a_traced_grid(case):
    """A stretch of 0 stands for 1, so its derivative is zero; from 1 GHz on, that point included, the band has none."""
    make, name, point = ABSORBERS[case]
    unit = point or 1.0

    def read(scaled):
        return profile(make(name, scaled * unit))

    at = point / unit
    plain = np.asarray(read(at))
    value, slope = jax.jvp(read, (at,), (1.0,))
    expected = np.zeros_like(plain, dtype=np.float64)
    if case not in FLAT:
        expected = (np.asarray(read(at + 1e-2), np.float64) - np.asarray(read(at - 1e-2), np.float64)) / 2e-2
    size = np.max(np.abs(plain))
    for got in (value, jax.jit(read)(at), jax.vmap(read)(jnp.array([at, 0.7]))[0]):
        np.testing.assert_allclose(got, plain, atol=2e-6 * size)
    np.testing.assert_allclose(slope, expected, atol=1e-3 * np.max(np.abs(expected)) + 3e-5 * size)
    assert np.any(expected) == (case not in FLAT)
    weights = jnp.asarray(np.random.default_rng(1).normal(size=plain.shape), plain.dtype)
    back = jax.grad(lambda scaled: jnp.vdot(weights, read(scaled)))
    for got in (back(at), jax.jit(back)(at)):
        np.testing.assert_allclose(got, jnp.vdot(weights, slope), atol=1e-4 * np.sum(np.abs(weights * slope)) + 1e-6)


@pytest.mark.parametrize("step", [1e-15, 5e-15])
def test_a_small_time_step_keeps_the_absorber_and_its_slope(step):
    """A pinned step far below the Courant step: the decay per step is about 1e-4 and must keep its digits."""
    grid = make_nonuniform_grid((12 * MM, 12 * MM), np.linspace(0.85, 1.15, 12) * MM, MM, 8, dt=step)

    def read(band):
        return init_cpml(grid._replace(freq_max=band * 1e9))[0].x_lo

    plain = read(0.5)
    value, slope = jax.jvp(read, (0.5,), (1.0,))
    for got in (value, jax.jit(read)(0.5), jax.tree.map(lambda leaf: leaf[0], jax.vmap(read)(jnp.array([0.5, 0.7])))):
        for name in plain._fields:
            array = np.asarray(getattr(plain, name))
            bar = 9 * np.spacing(np.max(np.abs(array)))
            np.testing.assert_allclose(getattr(got, name), array, rtol=0, atol=bar, err_msg=name)

    def exact(band):
        shift = 0.05 * band * (1 - np.asarray(rho))
        decay = np.expm1(-(sigma + shift) * step / EPS_0)
        return sigma * decay / (sigma + shift)

    rho = 1 - np.arange(8) / 7
    sigma = np.asarray(plain.sigma[0], np.float64) * rho**3
    np.testing.assert_allclose(exact(0.5), np.asarray(plain.c, np.float64), rtol=3e-7)
    difference = (exact(0.55) - exact(0.45)) / 0.1
    np.testing.assert_allclose(slope.c, difference, atol=5e-3 * np.max(np.abs(difference)))
    np.testing.assert_allclose(jax.jacrev(read)(0.5).c, slope.c, atol=5e-3 * np.max(np.abs(difference)))


@pytest.mark.parametrize("name, point", [("kappa_max", 5.0), ("freq_max", 0.5e9)])
def test_a_traced_input_of_a_narrow_type_computes_in_the_coefficient_type(name, point):
    def read(value):
        return profile(uniform(name, value))

    narrow = jnp.bfloat16(point)
    plain = np.asarray(read(float(narrow)))
    np.testing.assert_allclose(jax.jit(read)(narrow), plain, rtol=2e-6, atol=2e-6 * np.max(np.abs(plain)))


class HostBall:
    """A user's ball whose mask is computed in NumPy, so that a compiled call can export it."""

    def mask_on_coords(self, x, y, z):
        at = np.meshgrid(x, y, z, indexing="ij")
        return sum((c - 6 * MM) ** 2 for c in at) <= (3 * MM) ** 2

    def mask(self, grid):
        raise NotImplementedError

    def bounding_box(self):
        return (3 * MM,) * 3, (9 * MM,) * 3


class HostBlock(HostBall):
    def mask_on_coords(self, x, y, z):
        return np.ones((x.size, y.size, z.size), dtype=bool)


def exported(hole, *shapes):
    block, ball = shapes or (Box((MM,) * 3, (11 * MM,) * 3), Sphere((6 * MM,) * 3, 3 * MM))
    sim = Simulation(20e9, (12 * MM,) * 3, dx=MM, boundary="cpml", cpml_layers=4)
    sim.add_material("body", eps_r=2.0)
    sim.add_material("hole", eps_r=hole)
    sim.add(block, material="body")
    sim.add(ball, material="hole")
    return jnp.asarray(rfx.export_geometry_sdf(sim, resolution=MM))


def test_an_exported_hole_keeps_its_place_under_a_derivative():
    hole, body = exported(1.0), exported(3.0)
    assert np.count_nonzero(np.sign(hole) != np.sign(body)) > 50
    value, slope = jax.jvp(exported, (1.0,), (1.0,))
    np.testing.assert_array_equal(value, hole)
    assert not np.any(slope)
    np.testing.assert_array_equal(jax.jvp(exported, (3.0,), (1.0,))[0], body)


def test_a_compiled_export_raises_where_the_hidden_material_is_vacuum():
    def read(hole):
        return exported(hole, HostBlock(), HostBall())

    compiled = jax.jit(read)
    np.testing.assert_array_equal(compiled(3.0), read(3.0))
    assert np.any(np.sign(read(1.0)) != np.sign(read(3.0)))
    with pytest.raises(Exception, match="is vacuum at this value, so its shape is a hole"):
        np.asarray(compiled(1.0))
        jax.effects_barrier()


def test_the_outermost_layer_keeps_a_slope_far_below_the_rounding_of_its_value():
    """The peak shift is 0 there, so c is b - 1, with a slope of 4e-8 on a value of -1."""
    def outermost(name):
        def read(scale):
            widths = jnp.array([1.1] * 5 + [0.9] + [1.1] * 6) * MM * scale
            grid = make_nonuniform_grid((12 * MM, 12 * MM), widths, MM, 2)
            return getattr(init_cpml(grid)[0].x_lo, name)[0]
        return read

    slope, c = jax.grad(outermost("b"))(1.0), outermost("c")
    assert slope != 0
    for got in (jax.grad(c)(1.0), jax.jit(jax.grad(c))(1.0), jax.jvp(c, (1.0,), (1.0,))[1]):
        np.testing.assert_allclose(got, slope, rtol=1e-5)


def sized(size, name):
    shapes = {
        "radius": lambda: Sphere((6 * MM,) * 3, size),
        "centre": lambda: Sphere((2 * size, 6 * MM, 6 * MM), 3 * MM),
        "corner": lambda: Box((MM,) * 3, (2 * size, 6 * MM, 6 * MM)),
        "wire": lambda: PolylineWire(((3 * MM, 3 * MM, 6 * MM), (9 * MM, 9 * MM, 6 * MM)), size / 2),
        "resolution": lambda: Sphere((6 * MM,) * 3, 3 * MM),
    }
    sim = Simulation(20e9, (12 * MM,) * 3, dx=MM, boundary="cpml", cpml_layers=4)
    sim.add_material("body", eps_r=2.0)
    sim.add(shapes[name](), material="body")
    return jnp.sum(jnp.asarray(rfx.export_geometry_sdf(sim, resolution=size / 3 if name == "resolution" else MM)))


@pytest.mark.parametrize("name", ["radius", "centre", "corner", "wire", "resolution"])
def test_an_export_refuses_a_traced_size(name):
    assert np.isfinite(sized(3 * MM, name))
    traced = "resolution" if name == "resolution" else r"the shape of geometry\[0\]"
    for call in (jax.grad(sized), jax.jit(sized, static_argnums=1)):
        with pytest.raises(NonDifferentiableEntry, match=f"export_geometry_sdf: {traced} is traced"):
            call(3 * MM, name)


@pytest.mark.parametrize("component", ["ez", "hz"])
def test_snapshot_times_follow_traced_widths(component):
    def times(shift):
        widths = (jnp if isinstance(shift, jax.core.Tracer) else np).asarray(WIDTHS) * (1 + shift * CHANGE)
        grid = make_nonuniform_grid((10 * MM, 10 * MM), widths, MM, 3)
        return snapshot_axes(grid, SnapshotSpec(interval=10, components=(component,)), 60)[component].times_s

    plain = times(0.0)
    assert isinstance(plain, np.ndarray) and plain.dtype == np.float64
    value, slope = jax.jvp(times, (0.0,), (1.0,))
    difference = (4 * (times(0.025) - times(-0.025)) / 0.05 - (times(0.05) - times(-0.05)) / 0.1) / 3
    np.testing.assert_allclose(value, plain, rtol=1e-6)
    np.testing.assert_allclose(jax.jit(times)(0.0), plain, rtol=1e-6)
    assert np.max(np.abs(slope)) > 0
    np.testing.assert_allclose(slope, difference, atol=1e-3 * np.max(np.abs(difference)))
