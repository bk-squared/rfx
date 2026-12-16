"""The full-tensor E update uses the same physical supports for loss and ε."""

import jax
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation, Sphere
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
    normal = eps[2, 4, 4, 3]
    assert normal == pytest.approx(1 / (0.75 / 4 + 0.25 / outside_eps))
    expected = float(normal)**2 * (0.75 * 0.25 / 4**2 + 0.25 * outside_sigma / outside_eps**2)
    tol = 9 * np.spacing(np.float32(0.25))
    assert abs(sigma[2, 4, 4, 3] - expected) <= tol
    fraction = 0.25 / (0.5 + (0.625 if graded else 0.5))
    tangential = fraction * 0.25 + (1 - fraction) * outside_sigma
    np.testing.assert_allclose(sigma[:2, 4, 4, 4], tangential, rtol=0, atol=tol)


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
    """The same normal derivative applies to the exact Box and planar cap rules."""
    for caps in (False, True):
        sim = slab(graded, upper=(2., 0.25), caps=caps)
        sim.run(n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True)
    eps_n = 1 / (0.75 / 4 + 0.25 / 2)
    expected = eps_n**2 * (0.75 * 0.25 / 4**2 + 0.25 * 0.25 / 2**2)
    box, cap = (sigma[2, 4, 4, 3] for _, sigma in operands)
    assert box == cap
    assert abs(float(box) - expected) <= 9 * np.spacing(np.float32(0.25))


def test_loss_at_sphere_inside_filled_box(operands):
    """At the lower pole the normal crosses both media, despite equal loss."""
    sim = slab(False, depth=0.008)
    sim.add_material("insert", eps_r=2., sigma=0.25)
    sim.add(Sphere((0.004, 0.004, 0.00575), 0.002), material="insert")
    sim.run(n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True)
    (_, sigma), = operands
    expected = (0.75 / 4 + 0.25 / 2)**-2 * (0.75 * 0.25 / 4**2 + 0.25 * 0.25 / 2**2)
    assert abs(float(sigma[2, 4, 4, 3]) - expected) <= 9 * np.spacing(np.float32(0.25))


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


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_no_traced_sigma(entry):
    def solve(sigma):
        sim = slab(False, sigma=sigma)
        return getattr(sim, entry)(n_steps=1, subpixel_smoothing="full_tensor").time_series

    with pytest.raises(RfxUnsupported, match="traced conductivity .*lower"):
        jax.jit(solve)(0.25)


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
    cells = MaterialArrays(ones, stamp, ones, sigma_lumped=(None, None, stamp),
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
