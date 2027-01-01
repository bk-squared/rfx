"""One drawing gives one set of smoothed edges, whether its numbers are plain, compiled or differentiated."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.smoothing import compute_smoothed_eps
from rfx.grid import Grid
from tests._lossy_edge_scenes import MESHES, SIDE, assembled, fixed_dielectrics, scene


def near(actual, expected):
    """Within 9 units in the last place of each component's largest value."""
    for got, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        reference = np.asarray(reference, np.float32)
        assert np.isfinite(reference).all()
        np.testing.assert_allclose(np.asarray(got, np.float32), reference, rtol=0,
                                   atol=9 * np.spacing(np.max(np.abs(reference))))


def traced(build, value):
    return jax.jvp(build, (jnp.float32(value),), (jnp.float32(1),))[0]


def slab_with_a_hole(inset, eps=11.7):
    """The faces lie ``inset`` cells inside mesh planes."""
    h = 1.5e-5
    grid = Grid(1e9, (10 * h, 10 * h, 12 * h), dx=h, cpml_layers=0)
    low, high = (1 + inset) * h, (9 - inset) * h
    slab = Box((low, low, (3 + inset) * h), (high, high, (9 - inset) * h))
    hole = Cylinder((5 * h, 5 * h, 6 * h), 2.3 * h, 10 * h)
    return jnp.stack(compute_smoothed_eps(grid, [(slab, eps), (hole, 1.)], dtype=jnp.float32))


@pytest.mark.parametrize("inset", [1e-14, 1e-13, 1e-12, 1e-10, 9e-10, 1e-9, 1e-7])
def test_faces_a_hair_off_the_mesh_planes_give_the_edges_of_faces_on_them(inset):
    exact = np.asarray(slab_with_a_hole(0.))
    assert 5. < exact.max() and np.count_nonzero((exact > 1.) & (exact < 11.6)) > 500
    np.testing.assert_allclose(slab_with_a_hole(inset), exact, rtol=0, atol=1e-5 * exact.max())


@pytest.mark.parametrize("inset, compiled", [(0., False), (1e-13, False), (1e-10, True), (0.25, False)])
def test_a_traced_permittivity_gives_the_plain_edges(inset, compiled):
    """A traced permittivity is mixed in single precision, which leaves up to 5e-6 of its largest value."""
    def build(eps):
        return slab_with_a_hole(inset, eps)

    plain = np.asarray(build(11.7))
    got = jax.jit(build)(jnp.float32(11.7)) if compiled else traced(build, 11.7)
    np.testing.assert_allclose(got, plain, rtol=0, atol=1e-5 * plain.max())


def test_a_radius_of_any_number_type_where_two_cylinders_touch():
    h = 2.**-10
    grid = Grid(1e9, (8 * h,) * 3, dx=h, cpml_layers=0)

    def build(r):
        shapes = [(Cylinder((h, 0., 4 * h), r, 12 * h), 9.), (Cylinder((h, 8 * h, 4 * h), 5 * h, 12 * h), 5.)]
        return compute_node_tensor_eps(grid, shapes).diagonal

    plain = build(5 * h)
    assert float(plain[1][4, 4, 6]) == pytest.approx(5.0087, abs=1e-4)
    for values in (build(np.float32(5 * h)), build(jnp.float32(5 * h)), traced(build, 5 * h)):
        near(values, plain)


@MESHES
@pytest.mark.parametrize("body", [
    pytest.param((lambda r: Cylinder((0.004, 0.004, 0.0021), r, 0.0042), 0.00263), id="cylinder-off-node"),
    pytest.param((lambda r: Cylinder((0.004, 0.004, 0.002), r, 0.004), 0.003), id="cylinder-on-node"),
    pytest.param((lambda r: Sphere((0.0041, 0.0039, 0.0043), r), 0.0026), id="sphere-off-node"),
    pytest.param((lambda r: Sphere((0.004, 0.004, 0.004), r), 0.003), id="sphere-on-node"),
])
def test_a_traced_radius_of_a_lossy_body_under_full_tensor(graded, body):
    shape, radius = body
    fixed = scene(graded, (shape(radius), 4., 0.25))
    grid, cells = fixed._build_realized_grid(), assembled(fixed)

    def build(r):
        edges = fixed_dielectrics(scene(graded, (shape(r), 4., 0.25)), grid, cells, "full_tensor")
        return edges.diagonal, edges.sigma

    plain = build(float(np.float32(radius)))
    assert max(float(np.max(s)) for s in plain[1]) > 0.2 and SIDE > 2 * radius
    near(traced(build, radius), plain)


def rods(size, count):
    h = 1e-3
    grid = Grid(10e9, (7 * h, 17 * h, 17 * h), dx=h, cpml_layers=0)
    drawn = [(Cylinder((3.3 * h, y * h, z * h), size * 1.8 * h, 4 * h, "x"), eps)
             for y, z, eps in ((4.8, 5.1, 4.), (5.0, 11.8, 4.), (12.0, 4.9, 6.), (11.9, 12.1, 6.))]
    return sum(jnp.sum(edge ** 2) for edge in compute_smoothed_eps(grid, drawn[:count], dtype=jnp.float32))


def test_the_compiled_gradient_by_a_radius_holds_no_barrier():
    """A GPU compiler can refuse a program with one: "HloEvaluator does not implement the opt-barrier opcode"."""
    program = jax.jit(jax.grad(rods), static_argnums=1).lower(jnp.float32(1.), 1).as_text()
    assert "stablehlo.while" in program
    assert "optimization_barrier" not in program


@pytest.mark.gpu
def test_a_gradient_by_the_radius_of_two_rods_compiles_on_a_card():
    """The CPU value is uncompiled: the compiler's memory doubles with each doubling of the rods."""
    with jax.default_device(jax.devices("gpu")[0]):
        compiled = float(jax.jit(jax.grad(rods), static_argnums=1)(jnp.float32(1.013), 2))
    with jax.default_device(jax.devices("cpu")[0]):
        plain = float(jax.grad(rods)(jnp.float32(1.013), 2))
    assert plain != 0
    np.testing.assert_allclose(compiled, plain, rtol=1e-4)


@pytest.mark.parametrize("copies", [[(-1, 1, -1), (2, 1, 1), (0, -1, 2)],
                                    [(-1, 1, -1), (-2, 1, 1), (-2, 0, -1), (0, -2, 1)]], ids=["three", "four"])
@pytest.mark.parametrize("plain", [True, False], ids=["plain", "compiled"])
def test_copies_of_one_rod_that_differ_in_the_last_digit_give_that_rod(copies, plain):
    """Each copy lies in the next one within the rounding, and the last in the first: one of them has to stay."""
    h = 2.**-10
    grid = Grid(1e9, (7 * h,) * 3, dx=h, cpml_layers=0)

    def moved(value, units):
        return float(value * h + units * np.spacing(value * h))

    def build(height, copies):
        rods = [Cylinder((moved(3.3, x), moved(3.6, y), height), moved(1.2, r), 2.3 * h) for x, y, r in copies]
        return jnp.stack(compute_smoothed_eps(grid, [(rod, 4.5) for rod in rods], dtype=jnp.float32))

    one = np.asarray(build(3.4 * h, [(0, 0, 0)]))
    assert np.count_nonzero(one > 1.) > 50
    got = build(3.4 * h, copies) if plain else traced(lambda height: build(height, copies), 3.4 * h)
    np.testing.assert_allclose(got, one, rtol=0, atol=1e-5 * one.max())


@pytest.mark.parametrize("cell", [4.5, 5.5, 6.5])
def test_a_traced_face_on_a_half_cell_leaves_every_cell_read(cell):
    h = 3e-4
    grid = Grid(1e9, (24 * h,) * 3, dx=h, cpml_layers=0)

    def edges(low):
        slab = Box((0.,) * 3, (24 * h, 24 * h, 4.3 * h))
        body = Box((3.3 * h, low, 4.3 * h), (15.7 * h, low + 6 * h, 13.6 * h))
        return jnp.stack(tuple(compute_smoothed_eps(grid, [(slab, 2.2), (body, 4.)], dtype=jnp.float32)))

    np.testing.assert_allclose(jax.jit(edges)(jnp.float32(cell * h)), edges(cell * h), atol=3e-4)
