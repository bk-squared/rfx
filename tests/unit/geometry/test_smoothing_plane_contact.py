"""Dielectric contact on the smoother's node and centre lines."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry import _smoothing_slabs
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid, coords_from_uniform_grid
from rfx.geometry.smoothing import (
    _line_interval, compute_smoothed_eps, compute_smoothed_eps_nonuniform,
)
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid


def drawing(offset, inset=0.):
    h = 1.5e-5
    grid = Grid(1e12, (20*h, 20*h, 40*h), dx=h, cpml_layers=0)
    z = coords_from_uniform_grid(grid).z
    low, high = z[7] + offset*h, z[13] + (offset if not inset else -offset)*h
    slab = Box(((4+inset)*h, (4+inset)*h, low), ((16-inset)*h, (16-inset)*h, high))
    hole = Cylinder((10*h, 10*h, (low+high)/2), 2.3*h, high-low+4*h)
    return grid, [(slab, 11.7), (hole, 1.)]


def check_mirror(yee, full, axis, total, indices, period=None):
    def reflect(shift=0):
        reflected = total - indices - shift
        return reflected if period is None else reflected % period

    for diagonal in (yee, full):
        for a, values in enumerate(diagonal):
            data = np.asarray(values)
            np.testing.assert_allclose(data.take(indices, axis), data.take(reflect(a == axis), axis),
                                       rtol=0, atol=1e-6)
    tensors = np.asarray(full.nodes.triplets)
    signs = np.arange(8) ^ (4 >> axis)
    reflection = np.eye(3)
    reflection[axis, axis] = -1
    other = tensors[signs].take(reflect(), axis+1)
    np.testing.assert_allclose(tensors.take(indices, axis+1), reflection @ other @ reflection,
                               atol=1e-6, rtol=0)


@pytest.mark.parametrize('offset', [0., .5], ids=['nodes', 'centres'])
def test_hole_crossing_slab(offset):
    grid, shapes = drawing(offset)
    yee = compute_smoothed_eps(grid, shapes, dtype=np.float32)
    full = compute_node_tensor_eps(grid, shapes)
    check_mirror(yee, full, 2, int(20+2*offset), np.arange(5, 16))
    if offset:
        np.testing.assert_allclose(yee[2][8, 9, 7], 1.699967, atol=1e-6)
    else:
        np.testing.assert_allclose(yee[0][7, 9, 7], 4.207687, atol=1e-6)
        np.testing.assert_allclose(full[0][9, 7, 7], 6.340840, atol=1e-6, rtol=0)
        bare = (11.7+1)/2
        np.testing.assert_allclose(full[0][9, 7, 7], bare, rtol=0,
                                   atol=.00916 + np.spacing(np.float32(bare))/2)
        np.testing.assert_allclose(full[2][8, 8, 7], 11.358387, atol=1e-6)
        assert full[2][8, 8, 6] == 1.


def ulp_steps(value, steps):
    for _ in range(abs(steps)):
        value = np.nextafter(value, np.inf if steps > 0 else -np.inf)
    return float(value)


def slab_with_hole(h, low, high):
    slab = Box((4*h, 4*h, low), (16*h, 16*h, high))
    hole = Cylinder((10*h, 10*h, (low+high)/2), 2.3*h, high-low+4*h)
    return [(slab, 11.7), (hole, 1.)]


def assert_same_realization(grid, shapes, reference, total, indices):
    yee = compute_smoothed_eps(grid, shapes, dtype=np.float32)
    full = compute_node_tensor_eps(grid, shapes)
    check_mirror(yee, full, 2, total, indices)
    expected = (compute_smoothed_eps(grid, reference, dtype=np.float32), compute_node_tensor_eps(grid, reference))
    for actual, wanted in zip((yee, full), expected):
        for a, b in zip(actual, wanted):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-6)


@pytest.mark.parametrize('steps', [(-1, 0), (0, 1), (1, -1), (-2, 2)],
                         ids=['lower-below', 'upper-above', 'both-inside', 'both-outside-two'])
def test_faces_within_rounding_of_nodes(steps):
    h = 1.5e-5
    grid, exact = drawing(0.)
    z = coords_from_uniform_grid(grid).z
    shapes = slab_with_hole(h, ulp_steps(z[7], steps[0]), ulp_steps(z[13], steps[1]))
    assert_same_realization(grid, shapes, exact, 20, np.arange(5, 16))


def test_cell_written_as_a_product():
    h = 15.0*1e-6
    grid = Grid(1e12, (20*h, 20*h, 40*h), dx=h, cpml_layers=0)
    z = coords_from_uniform_grid(grid).z
    assert z[7] != 105e-6 and z[15] == 225e-6
    assert_same_realization(grid, slab_with_hole(h, 105e-6, 225e-6), slab_with_hole(h, z[7], z[15]),
                            22, np.arange(5, 18))


@pytest.mark.parametrize('steps', [(-1, 0), (0, 1), (1, -1)], ids=['lower-below', 'upper-above', 'both-inside'])
def test_faces_within_rounding_of_centres(steps):
    h = 1.5e-5
    grid, exact = drawing(.5)
    z = coords_from_uniform_grid(grid).z
    shapes = slab_with_hole(h, ulp_steps(z[7] + .5*h, steps[0]), ulp_steps(z[13] + .5*h, steps[1]))
    assert_same_realization(grid, shapes, exact, 21, np.arange(5, 17))


def test_traced_faces_within_rounding_of_nodes():
    h = 1.5e-5
    grid, exact = drawing(0.)
    z = coords_from_uniform_grid(grid).z
    expected = compute_smoothed_eps(grid, exact, dtype=np.float32)

    def sample(low, high):
        return compute_smoothed_eps(grid, slab_with_hole(h, low, high), dtype=np.float32)

    with jax.enable_x64():
        traced = jax.jit(sample)(jnp.asarray(ulp_steps(z[7], -1)), jnp.asarray(ulp_steps(z[13], 1)))
    for actual, wanted in zip(traced, expected):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(wanted), rtol=0,
                                   atol=9*np.spacing(np.float32(11.7)))


@pytest.mark.parametrize('upper', [False, True])
def test_ordinary_face_derivative(upper):
    h = 2.**-10
    grid = Grid(1e9, (6*h,)*3, dx=h, cpml_layers=0)

    def sample(z):
        low, high = (-1., z) if upper else (z, 1.)
        slab = Box((-1., -1., low), (1., 1., high))
        return compute_smoothed_eps(grid, [(slab, 4.)], dtype=np.float64)[0][3, 3, 3]

    with jax.enable_x64():
        z, step = 3*h, h/1024
        value, derivative = jax.jvp(sample, (z,), (1.,))
        np.testing.assert_allclose(value, 2.5)
        np.testing.assert_allclose(derivative, (3 if upper else -3)/h)
        for delta in (-step, step):
            np.testing.assert_allclose((sample(z+delta) - value)/delta, derivative, rtol=1e-9)


def assert_bytes(expected, actual):
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        assert (a.dtype, a.shape, np.asarray(a).tobytes()) == (b.dtype, b.shape, np.asarray(b).tobytes())


@pytest.mark.parametrize('offset, expected', [
    (.25, [[1.57219255, 3.675, 3.674995, .24999955],
           [1.8381666, 3.1836734, 3.183669, .055532224]]),
    (1e-9, [[1.7278912, 6.35, 6.3499947, .49999946],
            [1.8381666, 11.7, 11.699941, .9999894]]),
])
def test_off_plane_uses_uncorrected_arithmetic(monkeypatch, offset, expected):
    """Parent 4df0169b0, Ex and Ez near the hole, including a sub-float32 inset."""
    from rfx.geometry._smoothing_contact import ContactGrid

    grid, shapes = drawing(offset, inset=.25)

    def yee(eps):
        pairs = [(shapes[0][0], eps), shapes[1]]
        return compute_smoothed_eps(grid, pairs, dtype=np.float32)

    def evaluate():
        return (compute_node_tensor_eps(grid, shapes), yee(11.7),
                jax.jvp(yee, (jnp.float32(11.7),), (jnp.float32(1),)))

    with jax.enable_x64(False):
        actual = evaluate()
        full, host, (value, tangent) = actual
        outputs = (full, host, value, tangent)
        edges = [[a[0][9, 7, 7] for a in outputs], [a[2][8, 8, 7] for a in outputs]]
        np.testing.assert_array_equal(edges, np.asarray(expected, np.float32))
        monkeypatch.setattr(ContactGrid, 'contact', lambda *args: None)
        assert_bytes(evaluate(), actual)


def test_concrete_jax_radius_off_plane():
    """The represented radius exceeds 3h, even while tracing the permittivity."""
    h = 1.5e-5
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    glass = Cylinder((h, h, 4.13*h), jnp.float32(3*h), 12.01*h)
    cap = Cylinder((4.1*h, 4.12*h, 2.6*h), 10.13*h, 4.02*h)

    def sample(eps):
        return compute_smoothed_eps(grid, [(glass, eps), (cap, 3.)], dtype=np.float32)[2][4, 1, 4]

    with jax.enable_x64(False):
        value, tangent = jax.jvp(sample, (9.,), (1.,))
        np.testing.assert_array_equal([sample(9.), value, tangent],
                                      np.float32([4.0540543, 4.0540533, .07913314]))
        np.testing.assert_allclose(jax.jit(sample)(9.), value, rtol=0, atol=9*np.spacing(np.float32(value)))


@pytest.mark.parametrize('z, height', [(3.65, 5.38), (3.625, 5.25)], ids=['off', 'cap'])
def test_off_plane_cylinder_radius_jit(z, height):
    """The radius derivative, compiled and batched, is the uncompiled one even when the other cylinder touches.

    The value and slope of one edge each are compared with those of a float64 build of the same drawing.
    """
    h = 2.**-11
    grid = Grid(3e9, (8*h,)*3, dx=h, cpml_layers=0)
    cut = Cylinder((4.32*h, 3.823*h, z*h), .733*h, height*h, axis='z')

    def sample(radius, eps):
        body = Cylinder((4.12*h, 3.71*h, 3.35*h), radius, 4.26*h, axis='x')
        return compute_smoothed_eps(grid, [(body, eps), (cut, 1.)], dtype=np.float32)

    def derivative(radius, eps):
        return jax.jvp(sample, (radius, eps), (1., 0.))

    compiled = jax.jit(derivative)
    with jax.enable_x64(False):
        args = jnp.float32([1.901, 1.842])*h, jnp.float32([5.32, 5.32])
        batches = jax.jit(jax.vmap(derivative))(*args), jax.vmap(compiled)(*args)
        for i, (radius, slope_ex) in enumerate(((1.901, 32025.346782255), (1.842, 22958.399185965))):
            direct = derivative(radius*h, 5.32)
            for actual, in_float64 in ((direct[0][1][5, 3, 2], 2.795056533538), (direct[1][0][3, 3, 5], slope_ex)):
                np.testing.assert_allclose(actual, in_float64, rtol=0, atol=9*np.spacing(np.float32(in_float64)))
            results = [compiled(radius*h, 5.32), *(jax.tree.map(lambda a: a[i], b) for b in batches)]
            for value, tangent in results:
                for actual, expected in zip(jax.tree.leaves((value, tangent)), jax.tree.leaves(direct)):
                    ulp = np.spacing(np.max(np.abs(np.asarray(expected))))
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=9*ulp)


def test_traced_radius_off_plane():
    h = 1.5e-5
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    cap = Cylinder((4.1*h, 4.12*h, 2.6*h), 10.13*h, 4.02*h)

    def sample(radius):
        glass = Cylinder((h, h, 4.13*h), radius, 12.01*h)
        return compute_smoothed_eps(grid, [(glass, 9.), (cap, 3.)], dtype=np.float32)[2][4, 1, 4]

    with jax.enable_x64(False):
        radius = jnp.float32(3*h)
        value, _ = jax.jvp(sample, (radius,), (jnp.float32(1),))
        np.testing.assert_array_max_ulp(np.asarray([sample(radius), value, jax.jit(sample)(radius)]),
                                        np.float32([4.0540543, 4.0540533, 4.0540533]), maxulp=9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_traced_graded_bound_off_plane(dtype):
    h = .0005
    dz = np.r_[np.full(4, .0004), np.full(4, .0006)]
    grid = make_nonuniform_grid((8*h, 8*h), dz, h, cpml_layers=0, cpml_axes='')

    def sample(z):
        slab = Box((-.01, -.01, z), (.01, .01, .01))
        return compute_smoothed_eps_nonuniform(
            grid, [(slab, 10.2)], background_eps=3.38, dtype=dtype)[0][4, 4, 4]

    with jax.enable_x64(dtype == np.float64):
        node = coords_from_nonuniform_grid(grid).z[4]
        z = jnp.asarray(node, dtype=dtype)
        value, tangent = jax.jvp(sample, (z,), (jnp.ones_like(z),))
        expected = (.0004*3.38 + .0006*10.2) / .001
        np.testing.assert_array_max_ulp(np.asarray([sample(z), value, jax.jit(sample)(z)]),
                                        np.asarray([expected]*3, dtype=dtype), maxulp=9)
        step = 1e-6
        slope = (sample(dtype(node+step)) - sample(dtype(node-step))) / (2*step)
        np.testing.assert_allclose(tangent, slope, rtol=1e-3 if dtype == np.float32 else 1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uniform_on_node_shape_derivative(dtype):
    h = 2.**-11
    grid = Grid(6e9, (8*h,)*3, dx=h, cpml_layers=0)

    def sample(z):
        slab = Box((-1., -1., z), (1., 1., 1.))
        return compute_smoothed_eps(grid, [(slab, 10.)], background_eps=2., dtype=dtype)[0][4, 4, 4]

    with jax.enable_x64(dtype == np.float64):
        z = jnp.asarray(coords_from_uniform_grid(grid).z[4], dtype=dtype)
        value, tangent = jax.jvp(sample, (z,), (jnp.ones_like(z),))
        step = .01*h
        slope = (sample(z+step) - sample(z-step)) / (2*step)
        rtol = 1e-3 if dtype == np.float32 else 1e-9
        np.testing.assert_allclose([value, tangent*h], [6., -8.], rtol=rtol)
        np.testing.assert_allclose(tangent, slope, rtol=rtol)


@pytest.mark.parametrize("full", [False, True])
def test_isolated_graded_face_limits(full):
    """The full tensor accepts shape traces for a flat cap, but refuses a traced Box."""
    h = 2.**-10
    dz = h*np.array([1., 1., .75, 1.25, 1., 1., 1.25, .75, 1., 1.])
    grid = make_nonuniform_grid((6*h, 6*h), dz, h, cpml_layers=0, cpml_axes='')
    z = coords_from_nonuniform_grid(grid).z

    def sample(t, cap=False):
        low, high = z[3] + t*h, z[7] - t*h
        slab = (Cylinder((3.125*h, 3.125*h, (low+high)/2), 10*h, high-low)
                if cap else Box((-1., -1., low), (1., 1., high)))
        shapes = [(slab, 10.)]
        values = (compute_node_tensor_eps(grid, shapes, background_eps=2., field_dtype=np.float64)
                  if full else compute_smoothed_eps_nonuniform(
                      grid, shapes, background_eps=2., dtype=np.float64))
        return jnp.stack([v[3, 3, np.array([3, 7])] for v in values[:2]])

    with jax.enable_x64():
        value, slope = jax.jvp(lambda t: sample(t, cap=full), (0.,), (1.,))
        np.testing.assert_allclose(slope, -8., rtol=1e-9)
        for cap in ([False, True] if full else [False]):
            center = sample(0., cap)
            np.testing.assert_allclose(center, (.75*2. + 1.25*10.)/2, atol=1e-12, rtol=0)
            np.testing.assert_allclose(value, center, atol=1e-12, rtol=0)
            for delta in (-2.**-18, 2.**-18):
                side = sample(delta, cap)
                np.testing.assert_allclose((side-center)/delta, slope, rtol=1e-9)


def test_contact_beyond_ex_support_preserves_harmonic_mean():
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    layer = Box((-1.,)*3, (3.75*h, 1., 1.))
    far = Box((4.125*h, -1., 3*h), (1.,)*3)
    main = Box((-1.,)*3, (3.5*h, 1., 1.))
    shapes = [(layer, 2.), (far, 8.), (main, 4.)]
    ex = compute_smoothed_eps(grid, shapes, background_eps=10., dtype=np.float32)[0]
    np.testing.assert_allclose(ex[3, 3, 3], 1/(.5/4 + .25/2 + .25/10))


def test_node_to_centre_interval_in_permittivity_jvp():
    h = 1.5e-5
    grid = Grid(1e9, (3*h, 3*h, 150*h), dx=h, cpml_layers=0)
    low = coords_from_uniform_grid(grid).z[140]
    slab = Box((-.1, -.1, low), (.1, .1, low+h/2))

    def sample(eps):
        return compute_smoothed_eps(grid, [(slab, eps)], dtype=np.float32)[2][1, 1, 140]

    with jax.enable_x64(False):
        host = sample(4.)
        value, tangent = jax.jvp(sample, (4.,), (1.,))
        np.testing.assert_allclose(host, 1.6)
        np.testing.assert_array_max_ulp(np.asarray([value, tangent]), np.float32([host, .08]), maxulp=9)


def test_graded_face_weights():
    h = 2.**-10
    dz = h*np.array([1., 1., .75, 1.25, 1., 1., 1.25, .75, 1., 1.])
    grid = make_nonuniform_grid((10*h, 10*h), dz, h, cpml_layers=0, cpml_axes='')
    z = coords_from_nonuniform_grid(grid).z
    slab = Box((-1., -1., z[3]), (1., 1., z[7]))
    hole = Cylinder((4.5*h, 5*h, z[5]), 1.875*h, 9*h)
    shapes = [(Box((-1.,)*3, (1.,)*3), 2.), (slab, 10.), (hole, 1.)]
    yee = compute_smoothed_eps_nonuniform(grid, shapes, dtype=np.float32)
    full = compute_node_tensor_eps(grid, shapes)
    check_mirror(yee, full, 2, 10, np.arange(2, 9))
    outside = (2*dz[2] + 10*dz[3]) / (dz[2]+dz[3])
    np.testing.assert_allclose(yee[0][4, 3, 3], .375 + .625*outside, rtol=1e-6)


def test_periodic_image_and_slab_halo(monkeypatch):
    h = 2.**-10
    grid = Grid(1e9, (10*h,)*3, dx=h, cpml_layers=0, periodic_axes='x')
    slab = Box((-2*h, -1., -1.), (2*h, 1., 1.))
    hole = Cylinder((0., 4.5*h, 5*h), 1.875*h, 8*h, axis='x')
    shapes = [(slab, 9.), (hole, 1.)]

    def evaluate():
        return compute_smoothed_eps(grid, shapes, dtype=np.float32), compute_node_tensor_eps(grid, shapes)

    yee, full = evaluate()
    check_mirror(yee, full, 0, 0, np.arange(10), period=10)
    np.testing.assert_allclose(yee[1][8, 4, 3], .375 + .625*(1+9)/2, rtol=1e-6)
    monkeypatch.setattr(_smoothing_slabs, 'slab_width', lambda shape: 3)
    assert_bytes((yee, full), evaluate())


def test_sphere_tangent_stays_a_point():
    sphere = Sphere((0., 0., 0.), 1.)
    lo, hi = _line_interval(np, sphere, (1., 0., 0.), (0., 0., 1.), 2.)
    assert lo == hi == 0.


@pytest.mark.parametrize('x,y', [(5., 0.), (3., 4.)])
def test_wall_generator_under_a_cap(x, y):
    """A z-directed line lies on the radial wall. Its two sides are air and glass."""
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    glass = Cylinder(((4-x)*h, (4-y)*h, 4*h), 5*h, 12*h)
    cap = Cylinder((4*h, 4*h, 2.5*h), 10*h, 4*h)
    shapes = [(glass, 9.), (cap, 3.)]
    yee = compute_smoothed_eps(grid, shapes, dtype=np.float32)
    np.testing.assert_allclose(yee[2][4, 4, 4], 1/(.5/3 + .5/5), rtol=1e-6)


@pytest.mark.parametrize('reverse', [False, True])
def test_opposing_oblique_generators_under_a_cap(reverse):
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    pair = [(Cylinder(((4-3*s)*h, (4-4*s)*h, 4*h), 5*h, 12*h), eps)
            for s, eps in ((1, 9.), (-1, 5.))]
    cap = Cylinder((4*h, 4*h, 2.5*h), 10*h, 4*h)
    shapes = (pair[::-1] if reverse else pair) + [(cap, 3.)]
    yee = compute_smoothed_eps(grid, shapes, dtype=np.float32)
    np.testing.assert_allclose(yee[2][4, 4, 4], 1/(.5/3 + .5/7), rtol=1e-6)


def _partitioned_layer(h, eps, split, upper=None, *, cylinders=False):
    """Both drawings cut the x-directed sample line at 3.5h and 3.75h."""
    def layer(a, b):
        if cylinders:
            return Cylinder((0., 3*h, (a+b)*h/2), 3.75*h, (b-a)*h)
        return Box((0., 0., a*h), (3.75*h, 8*h, b*h))

    main = (Cylinder((1.5*h, 3*h, 3*h), 10*h, 4*h, axis='x') if cylinders
            else Box((0.,)*3, (3.5*h, 8*h, 8*h)))
    first = ([(layer(0, split), eps), (layer(split, 8), eps if upper is None else upper)]
             if split is not None else [(layer(0, 8), eps)])
    return [*first, (main, 4.)]


@pytest.mark.parametrize("full", [False, True])
def test_partition_preserves_operands_and_slope(full):
    """Full tensor refuses Box traces. Check its Box slope by centred differences."""
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)

    def sample(eps, split):
        pairs = _partitioned_layer(h, eps, split)
        if full:
            return compute_node_tensor_eps(grid, pairs, background_eps=10., field_dtype=np.float64)
        return compute_smoothed_eps(grid, pairs, background_eps=10., dtype=np.float32)

    def evaluate(split):
        if full:
            step = 2.**-16
            plus, minus = sample(2.+step, split), sample(2.-step, split)
            slopes = tuple((p-m)/(2*step) for p, m in zip(plus, minus))
        else:
            _, slopes = jax.jvp(lambda e: sample(e, split), (2.,), (1.,))
        return sample(2., split), slopes

    expected = 1/(.5/4 + .25/2 + .25/10)
    with jax.enable_x64(full):
        reference = evaluate(None)
        np.testing.assert_allclose([v[0][3, 3, 3] for v in reference],
                                   [expected, expected**2 * .25/2**2], rtol=1e-6)
        for split in (3.01, 3.):
            actual = evaluate(split)
            for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(reference)):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)


def _exposed_layer(h, case, cut, eps):
    """Move one shared face while keeping the layer's outer bounds fixed."""
    if case.startswith("x"):
        cuts = [0., 3., cut, 3.75] if case == "x-three" else [0., cut, 3.75]
        boxes = [(Box((a*h, 0., 0.), (b*h, 8*h, 8*h)), eps)
                 for a, b in zip(cuts, cuts[1:])]
        return boxes[::-1] if case == "x-upper-first" else boxes
    if case in ("z", "cylinder"):
        return _partitioned_layer(h, eps, cut, cylinders=case == "cylinder")[:-1]
    if case == "cylinder-three":
        cuts = [0., cut, 5., 8.]
        return [(Cylinder((0., 3*h, (a+b)*h/2), 3.75*h, (b-a)*h), eps)
                for a, b in zip(cuts, cuts[1:])]
    y, z = (cut, 3.) if case == "three-box-y" else (3., cut)
    return [(Box((0., a*h, 0.), (3.75*h, b*h, z*h)), eps) for a, b in ((0., y), (y, 8.))] + [
        (Box((0., 0., z*h), (3.75*h, 8*h, 8*h)), eps)]


@pytest.mark.parametrize("case", ["z", "x-lower-first", "x-upper-first", "x-three", "cylinder", "cylinder-three",
                                  "three-box-y", "three-box-z"])
@pytest.mark.parametrize("full", [False, True])
def test_exposed_partition_limits(case, full):
    """A layer cut inside one medium reads as the layer in one: 3/4 of a cell of it in series with the background.

    Moving the cut changes nothing, on either side of the sample's plane and on it, and nor does its derivative.
    """
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    index = (3, 1 if case.startswith("three-box") else 3, 3)
    plane = 3.5 if case.startswith("x") else 3.
    step = 2.**-18
    expected = 1/(.75/2 + .25/10)
    slope = expected**2 * .75/2**2

    def sample(cut, eps):
        pairs = _exposed_layer(h, case, cut, eps)
        if full:
            return compute_node_tensor_eps(grid, pairs, background_eps=10., field_dtype=np.float64)[0][index]
        return compute_smoothed_eps(grid, pairs, background_eps=10., dtype=np.float64)[0][index]

    with jax.enable_x64():
        positions = (plane-step, plane, plane+step, 3.01)
        np.testing.assert_allclose([float(sample(t, 2.)) for t in positions], expected, rtol=0, atol=1e-12)
        if full and not case.startswith("cylinder"):
            slopes = [(sample(t, 2.+step) - sample(t, 2.-step))/(2*step) for t in positions]
            np.testing.assert_allclose(slopes, slope, rtol=1e-9)
            return
        for t in positions[:3]:
            value, push = jax.linearize(sample, t, 2.)
            np.testing.assert_allclose([value, push(0., 1.)], [expected, slope], rtol=1e-9)
            np.testing.assert_allclose(push(1., 0.), 0., atol=1e-9)


def test_exposed_partition_independent_permittivities():
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)

    def sample(lower, upper):
        pairs = _partitioned_layer(h, lower, 3., upper=upper)[:-1]
        return compute_smoothed_eps(grid, pairs, background_eps=10., dtype=np.float32)

    host = sample(2., 2.)
    np.testing.assert_allclose(host[0][3, 3, 3], 1/(.75/2 + .25/10))
    args = (jnp.float32(2.), jnp.float32(2.))
    primal, tangent = jax.jvp(sample, args, (jnp.float32(1.), jnp.float32(1.)))
    np.testing.assert_allclose(tangent[0][3, 3, 3], 2.5**2 * .75/2**2, rtol=1e-6)
    for result in (primal, jax.jit(sample)(*args)):
        for actual, expected in zip(result, host):
            ulp = np.spacing(np.max(np.abs(np.asarray(expected))))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=9*ulp)


@pytest.mark.parametrize("full", [False, True])
def test_transverse_transition_in_series(full):
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    pairs = _partitioned_layer(h, 2., 3., upper=6.)
    values = (compute_node_tensor_eps(grid, pairs, background_eps=10.) if full
              else compute_smoothed_eps(grid, pairs, background_eps=10., dtype=np.float32))
    np.testing.assert_allclose(values[0][3, 3, 3], 1/(.5/4 + .25/((2+6)/2) + .25/10))


def test_full_tensor_partition_jvp():
    """A cylinder wall cut by two caps exercises the supported full-tensor JVP."""
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)

    def sample(eps, split):
        pairs = _partitioned_layer(h, eps, split, cylinders=True)
        return compute_node_tensor_eps(grid, pairs, background_eps=10.)[0][3, 3, 3]

    expected = 1/(.5/4 + .25/2 + .25/10)
    for split in (None, 3.):
        result = jax.jvp(lambda e: sample(e, split), (2.,), (1.,))
        np.testing.assert_allclose(result, [expected, expected**2 * .25/2**2], rtol=1e-6)


def test_overwritten_contact_preserves_harmonic_mean():
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    layer = Box((-1.,)*3, (3.75*h, 1., 1.))
    main = Box((-1.,)*3, (3.5*h, 1., 1.))

    def sample(z):
        hidden = [(Box((3.5625*h, -1., z*h), (3.6875*h, 1., 1.)), 8.)] if z else []
        pairs = hidden + [(layer, 2.), (main, 4.)]
        return compute_smoothed_eps(grid, pairs, background_eps=10., dtype=np.float32)

    reference = sample(None)
    np.testing.assert_allclose(reference[0][3, 3, 3], 1/(.5/4 + .25/2 + .25/10))
    for z in (3.01, 3.):
        np.testing.assert_allclose(sample(z), reference, rtol=1e-6)


@pytest.mark.parametrize("full", [False, True])
def test_noncollinear_generators_preserve_xy_symmetry(full):
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    cap = Cylinder((4*h, 4*h, 2.5*h), 10*h, 4*h)

    def sample(offsets):
        shapes = [(Cylinder(((4-x)*h, (4-y)*h, 4*h), 5*h, 12*h), eps)
                  for (x, y), eps in zip(offsets, (9., 5.))]
        shapes.append((cap, 3.))
        values = (compute_node_tensor_eps(grid, shapes) if full
                  else compute_smoothed_eps(grid, shapes, dtype=np.float32))
        return values[2][4, 4, 4]

    overlap = .25 * 3 / 4
    outside = .5*5 + (.5-overlap)*9 + overlap
    values = [sample([(3, 4), (3, -4)]), sample([(4, 3), (-4, 3)])]
    np.testing.assert_allclose(values, 1/(.5/3 + .5/outside), rtol=1e-6)


def test_slab_contact_memory():
    """The four-body Yee setup fits the previous 20.37 MiB slab budget."""
    import gc
    import tracemalloc

    h = 2.**-10
    grid = Grid(1e9, (24*h, 59*h, 59*h), dx=h, cpml_layers=0)
    box = Box((5*h,)*3, (11*h,)*3)
    shapes = [(Cylinder((8.5*h, 8*h, 8*h), 5*h, 16*h, axis=a), 4.) for a in 'xyz']
    compute_smoothed_eps(grid, [(box, 7.)], dtype=np.float32)
    gc.collect()
    tracemalloc.start()
    try:
        compute_smoothed_eps(grid, [*shapes, (box, 7.)], dtype=np.float32)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak / 2**20 <= 20.37


def test_the_contact_comparison_leaves_a_float32_derivative_alone():
    """JAX 0.12.1 forms the masks of a maximum's derivative after a local float64 region has closed."""
    from rfx.geometry._smoothing_contact import _near

    @jax.jit
    def read(x):
        with jax.enable_x64():
            hit = _near(jnp, jnp.asarray(x, jnp.float64), 1., 2.)
        return jnp.where(hit, x, 2 * x)

    assert jax.grad(read)(np.float32(1.)) == 1.
    assert jax.grad(read)(np.float32(.5)) == 2.


def test_a_jitted_loss_through_a_traced_mesh_has_a_derivative_in_float32():
    """The rounding floor reads the traced cells in float64 and hands no derivative back to the float32 mesh."""
    h = 2.0**-10
    profile = np.array([1., 1., 1.125, 1.25, 1.125, 1.], np.float32)*h
    with jax.enable_x64(False):
        def loss(stretch):
            grid = make_nonuniform_grid((6*h, 6*h), jnp.asarray(profile)*(1 + stretch), h, cpml_layers=0,
                                        dt=1e-12, dt_min_cell=.9*h)
            eps = compute_smoothed_eps_nonuniform(grid, [(Box((h, h, h), (4*h, 4*h, 3.375*h)), 4.)],
                                                  dtype=jnp.float32, nominal_h_max=1.25*h)
            return sum(jnp.sum(jnp.cos(jnp.arange(e.size, dtype=jnp.float32))*e.ravel()) for e in eps)

        at = np.float32(0.)
        outside, inside = jax.grad(jax.jit(loss))(at), jax.jit(jax.grad(loss))(at)
    assert outside.dtype == jnp.float32
    assert np.isfinite(outside) and outside != 0
    np.testing.assert_allclose(outside, inside, rtol=1e-4)
