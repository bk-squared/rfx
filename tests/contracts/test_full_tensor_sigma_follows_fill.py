"""The full-tensor E update uses the same physical supports for loss and ε."""

import jax
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, ModulatedGaussian, Simulation, Sphere
from rfx.errors import RfxUnsupported
from rfx.stepping import prepared


def slab(graded, *, sigma=0.25, depth=0.00375, upper=None, caps=False):
    """Place the face 3/4 of the way along a 1 mm edge."""
    profile = np.array([1, 1, 1, 1, 1.25, 1, 1, 0.75]) * 1e-3
    sim = Simulation(freq_max=10e9, domain=(0.008,) * 3, dx=0.001, boundary="pec",
                     **({"dz_profile": profile} if graded else {}))

    def layer(lo, hi):
        if caps:
            return Cylinder((0.004, 0.004, (lo + hi) / 2), 0.007, hi - lo)
        return Box((0., 0., lo), (0.008, 0.008, hi))

    sim.add_material("lower", eps_r=4., sigma=sigma)
    sim.add(layer(0., depth), material="lower")
    if upper:
        sim.add_material("upper", eps_r=upper[0], sigma=upper[1])
        sim.add(layer(depth, 0.008), material="upper")
    point = (0.004, 0.004, 0.003)
    sim.add_source(point, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=0.8),
                   amplitude_kind="current")
    sim.add_probe(point, "ez")
    return sim


def crossed(*media, freq=5e9):
    """Permittivity and conductivity at freq of (fraction, eps, sigma) layers crossed in series."""
    from rfx.core.yee import EPS_0

    z = 1 / (2 * np.pi * freq * EPS_0)
    value = 1 / sum(f / (eps - 1j * sigma * z) for f, eps, sigma in media)
    return value.real, -value.imag / z


@pytest.fixture
def operands(monkeypatch):
    """Observe the realized arrays that the two entries send to the stepper."""
    records = []
    advance = prepared.advance

    def read(product, *args, **kwargs):
        c = product.materials.components
        eps = c.eps if c.tensor is None else c.tensor.eps
        records.append((np.asarray(eps), np.asarray(c.sigma_update)))
        return advance(product, *args, **kwargs)

    monkeypatch.setattr(prepared, "advance", read)
    return records


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("upper", [None, (4., 0.125)])
def test_loss_on_cut_edges(graded, upper, operands):
    sim = slab(graded, upper=upper)
    options = dict(n_steps=3, subpixel_smoothing="full_tensor", skip_preflight=True)
    run = sim.run(**options)
    forward = sim.forward(**options)
    (eps, sigma), (eps_f, sigma_f) = operands
    np.testing.assert_array_equal(sigma, sigma_f)
    np.testing.assert_array_equal(eps, eps_f)
    np.testing.assert_array_equal(run.time_series, forward.time_series)
    outside_eps, outside_sigma = upper or (1., 0.)
    expected = crossed((0.75, 4., 0.25), (0.25, outside_eps, outside_sigma))
    assert (eps[2, 4, 4, 3], sigma[2, 4, 4, 3]) == pytest.approx(expected, rel=5e-5)
    fraction = 0.25 / (0.5 + (0.625 if graded else 0.5))
    tangential = fraction * 0.25 + (1 - fraction) * outside_sigma
    np.testing.assert_allclose(sigma[:2, 4, 4, 4], tangential, rtol=0,
                               atol=9 * np.spacing(np.float32(0.25)))


@pytest.mark.parametrize("graded", [False, True])
def test_zero_conductivity_is_exact(graded, operands):
    slab(graded, sigma=0.).run(n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True)
    np.testing.assert_array_equal(operands[0][1], 0.)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("depth,upper", [(0.008, None), (0.00375, (4., 0.25))])
def test_one_medium_keeps_arithmetic_sigma(graded, depth, upper, operands):
    sim = slab(graded, depth=depth, upper=upper)
    for smoothing in (False, "full_tensor"):
        sim.run(n_steps=1, subpixel_smoothing=smoothing, skip_preflight=True)
    (_, arithmetic), (_, smoothed) = operands
    np.testing.assert_array_equal(arithmetic, 0.25)
    assert smoothed.tobytes() == arithmetic.tobytes()


@pytest.mark.parametrize("graded", [False, True])
def test_equal_conductivity_across_different_permittivities(graded, operands):
    """The exact Box and the planar cap rules follow the same law."""
    for caps in (False, True):
        sim = slab(graded, upper=(2., 0.25), caps=caps)
        sim.run(n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True)
    expected = crossed((0.75, 4., 0.25), (0.25, 2., 0.25))
    for eps, sigma in operands:
        assert (eps[2, 4, 4, 3], sigma[2, 4, 4, 3]) == pytest.approx(expected, rel=5e-5)


def test_loss_at_sphere_inside_filled_box(operands):
    """At the lower pole the normal crosses both media, despite equal loss."""
    sim = slab(False, depth=0.008)
    sim.add_material("insert", eps_r=2., sigma=0.25)
    sim.add(Sphere((0.004, 0.004, 0.00575), 0.002), material="insert")
    sim.run(n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True)
    (eps, sigma), = operands
    expected = crossed((0.75, 4., 0.25), (0.25, 2., 0.25))
    assert (eps[2, 4, 4, 3], sigma[2, 4, 4, 3]) == pytest.approx(expected, rel=5e-5)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("sigma", [0.0025, 0.25, 2.5, 7.])
@pytest.mark.parametrize("outside_sigma", [0., 1.])
def test_edge_across_a_face_at_any_loss(graded, sigma, outside_sigma, operands):
    """Loss tangents 0.002 to 6.3 at 5 GHz, against the two layers in series."""
    slab(graded, sigma=sigma, upper=(2., outside_sigma)).run(
        n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True)
    (eps, conductivity), = operands
    expected = crossed((0.75, 4., sigma), (0.25, 2., outside_sigma))
    assert (eps[2, 4, 4, 3], conductivity[2, 4, 4, 3]) == pytest.approx(expected, rel=1e-3)
    assert (eps[2, 4, 4, 2], conductivity[2, 4, 4, 2]) == pytest.approx((4., sigma), rel=1e-6)


@pytest.mark.parametrize("graded", [False, True])
def test_conducting_sphere_decays(graded):
    """The field around a curved face at loss tangent 22 rings down over 300 periods."""
    profile = np.array([1, 1, 1, 1, 1.25, 1, 1, 0.75]) * 1e-3
    sim = Simulation(freq_max=40e9, domain=(0.008,) * 3, dx=0.001, boundary="pec",
                     **({"dz_profile": profile} if graded else {}))
    sim.add_material("ball", eps_r=4., sigma=100.)
    sim.add(Sphere((0.0041, 0.0039, 0.0043), 0.0026), material="ball")
    sim.add_source((0.001, 0.002, 0.003), "ez", waveform=ModulatedGaussian(f0=27e9, bandwidth=0.4),
                   amplitude_kind="current")
    sim.add_probe((0.007, 0.006, 0.003), "ez")
    trace = np.abs(np.asarray(sim.run(
        n_steps=6000, subpixel_smoothing="full_tensor", skip_preflight=True).time_series))
    assert trace[-500:].max() < 0.1 * trace.max()


@pytest.mark.parametrize("shape", [
    Box((0.,) * 3, (0.00275, 0.008, 0.008)),
    Cylinder((0.001375, 0.004, 0.004), 0.003, 0.00275, axis="x"),
])
def test_loss_across_slab_boundary(monkeypatch, shape):
    """The Ex edge from node 2 to the next slab's node 3 cuts the lossy face."""
    from rfx.geometry import _smoothing_slabs as slabs
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.grid import Grid

    grid = Grid(domain=(0.008,) * 3, dx=0.001, freq_max=10e9, cpml_axes="")
    windows = []
    iterate = slabs.Slabs.__iter__

    def counted(slabs):
        for region, record in iterate(slabs):
            windows.append(region[0])
            yield region, record

    def build():
        return np.asarray(compute_node_tensor_eps(
            grid, [(shape, 4.)], sigmas=(0.25,), field_dtype=np.float64).sigma)

    with jax.enable_x64():
        monkeypatch.setattr(slabs, "slab_width", lambda shape: shape[0])
        whole = build()
        monkeypatch.setattr(slabs, "slab_width", lambda shape: 3)
        monkeypatch.setattr(slabs.Slabs, "__iter__", counted)
        split = build()
    assert len(windows) > 1 and windows[0].stop == windows[1].start == 3
    expected = (0.75 / 4 + 0.25)**-2 * 0.75 * 0.25 / 4**2
    assert abs(split[0, 2, 4, 4] - expected) <= 9 * np.spacing(np.float32(0.25))
    assert whole.tobytes() == split.tobytes()


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("entry,error", [("run", TypeError), ("forward", RfxUnsupported)])
def test_no_cell_sigma_override(graded, entry, error):
    sim = slab(graded)
    with pytest.raises(error, match="sigma_override"):
        getattr(sim, entry)(n_steps=1, subpixel_smoothing="full_tensor",
                            sigma_override=np.zeros((9, 9, 9), dtype=np.float32))


def test_pad_midpoint_then_edge_stamps_and_film():
    """The low-level setup must keep the Kottke volume separate from both loads."""
    import jax.numpy as jnp

    from rfx.core.yee import MaterialArrays
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.grid import Grid
    from rfx.model.materials import with_components
    from rfx.model.tensor_operands import TensorOperands, step_tensor

    grid = Grid(freq_max=10e9, domain=(0.008,) * 3, dx=0.001, cpml_axes="x", cpml_layers=2)
    shape = Box((-0.01, 0., 0.), (0.02, 0.008, 0.00375))
    smoothed = compute_node_tensor_eps(grid, [(shape, 4.)], sigmas=(0.25,))
    ones = jnp.ones(grid.shape)
    at = (1, 4, 3)
    stamp = jnp.zeros_like(ones).at[at].set(0.5)
    film = jnp.zeros_like(ones).at[at].set(0.125)
    cells = MaterialArrays(ones, jnp.zeros_like(ones), ones, sigma_lumped=(None, None, stamp),
                           sigma_film=(None, None, film))
    tensor = step_tensor(cells, TensorOperands.of(smoothed))
    c = with_components(cells, grid, periodic=(False,) * 3, tensor=tensor).components
    expected = (0.75 / 4 + 0.25)**-2 * 0.75 * 0.25 / 4**2
    assert float(c.sigma[2][at]) == pytest.approx(expected)
    assert float(c.sigma_update[2][at]) == pytest.approx(expected + 0.5 + 0.125)
    assert float(c.sigma_update[1][1, 4, 4]) == pytest.approx(0.25 * 0.25)


def test_planar_triplets_at_cylinder_cap():
    """A flat cap uses the triplet rule without any exact Box replacement."""
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.grid import Grid

    grid = Grid(domain=(0.008,) * 3, dx=0.001, freq_max=10e9, cpml_axes="")
    cylinder = Cylinder((0.004, 0.004, 0.001875), 0.003, 0.00375)
    result = compute_node_tensor_eps(grid, [(cylinder, 4.)], sigmas=(0.25,))
    sigma = np.asarray(result.sigma)
    tol = 9 * np.spacing(np.float32(0.25))
    np.testing.assert_allclose(sigma[:2, 4, 4, 4], 0.25 * 0.25, rtol=0, atol=tol)
    normal = (0.75 / 4 + 0.25)**-2 * 0.75 * 0.25 / 4**2
    assert abs(float(sigma[2, 4, 4, 3]) - normal) <= tol


def test_mask_only_shape_uses_the_same_edges_as_epsilon():
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.grid import Grid

    class Mask:
        def mask(self, grid):
            return np.indices(grid.shape)[2] < 4

    grid = Grid(domain=(0.008,) * 3, dx=0.001, freq_max=10e9, cpml_axes="")
    result = compute_node_tensor_eps(grid, [(Mask(), 4.)], sigmas=(0.25,))
    sigma = np.asarray(result.sigma)
    np.testing.assert_array_equal(sigma[..., :4], 0.25)
    np.testing.assert_array_equal(sigma[..., 4:], 0.)


def mixed_scene():
    """Box, sphere and cylinder faces, overlaps and a lossless layer on one 10 mm grid."""
    return [
        (Box((0.0013, 0.0021, 0.0017), (0.0067, 0.0079, 0.00535)), 4.0, 0.3),
        (Sphere((0.0062, 0.0049, 0.0062), 0.0021), 2.5, 0.1),
        (Cylinder((0.0031, 0.0052, 0.0071), 0.0016, 0.0023, axis="z"), 3.1, 0.2),
        (Box((0.0005, 0.0005, 0.0080), (0.0095, 0.0095, 0.00925)), 6.0, 0.0),
    ]


def mixed_grid(graded):
    from rfx.grid import Grid

    if not graded:
        return Grid(domain=(0.010,) * 3, dx=0.001, freq_max=10e9, cpml_axes="")
    profile = np.array([1, 1, 1, 1, 1.25, 1, 0.8, 0.75, 1, 1.2]) * 1e-3
    return Simulation(freq_max=10e9, domain=(0.010,) * 3, dx=0.001, boundary="pec",
                      dz_profile=profile)._build_nonuniform_grid()


def mixed_build(grid, shift=0.0, loss=True):
    from rfx.geometry.node_tensor import compute_node_tensor_eps

    pairs = [(shape, eps + shift * sigma) for shape, eps, sigma in mixed_scene()]
    sigmas = tuple(sigma for *_, sigma in mixed_scene()) if loss else None
    return compute_node_tensor_eps(grid, pairs, sigmas=sigmas, field_dtype=np.float64)


@pytest.mark.parametrize("graded", [False, True])
def test_sigma_is_the_derivative_of_the_edge_permittivity(graded):
    """Each edge's sigma equals a central difference of the lossless edge permittivity.

    Every material's eps moves by ±h times its own sigma; the difference
    reads only the eps build, so it judges interface, bulk, Box blend and
    guard-fallback edges by the rule itself.
    """
    grid = mixed_grid(graded)
    h = 1e-6
    with jax.enable_x64():
        sigma = np.asarray(mixed_build(grid).sigma)
        plus, minus = (np.asarray(mixed_build(grid, s * h, loss=False).diagonal) for s in (1, -1))
    difference = (plus - minus) / (2 * h)
    assert np.count_nonzero((sigma > 0) & (sigma < 0.3)) > 100
    np.testing.assert_allclose(sigma, difference, rtol=0, atol=1e-8)


def test_slab_split_of_curved_faces(monkeypatch):
    """Slabs change a curved face's float64 sigma by at most rounding, never the eps diagonal."""
    from rfx.geometry import _smoothing_slabs as slabs

    grid = mixed_grid(False)
    with jax.enable_x64():
        whole = mixed_build(grid)
        monkeypatch.setattr(slabs, "slab_width", lambda shape: 3)
        split = mixed_build(grid)
    assert np.asarray(whole.diagonal).tobytes() == np.asarray(split.diagonal).tobytes()
    np.testing.assert_allclose(np.asarray(split.sigma), np.asarray(whole.sigma),
                               rtol=0, atol=8 * np.spacing(0.3))
