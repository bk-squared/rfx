"""Above a loss tangent of 6.4 a smoothed lossy edge fades from its complex permittivity to its cells."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Sphere
from rfx.core.yee import EPS_0
from rfx.stepping import prepared
from tests._lossy_edge_scenes import MESHES, SIDE, crossed, layer, rod, scene, slab

MODES = pytest.mark.parametrize("smoothing", [True, "full_tensor"], ids=["diagonal", "full_tensor"])
PER_TANGENT = 2 * np.pi * 5e9 * EPS_0 * 4.
BALL = Sphere((0.0041, 0.0039, 0.0043), 0.0026)


def ball(tangent):
    return [(BALL, 4., tangent * PER_TANGENT)]


def drilled_bar(tangent):
    return [(Box((0., 0.0009424, 0.0018899), (SIDE, 0.0069424, 0.0038899)), 4., tangent * PER_TANGENT),
            (Cylinder((0.0023544, 0.0041491, 0.0028899), 0.00197545, 0.004), 1., 0.)]


@pytest.fixture
def solve(monkeypatch):
    """(eps, sigma) of the E edges that a run or a forward of the bodies steps."""
    records = []
    advance = prepared.advance

    def read(product, *args, **kwargs):
        records.append(product.materials.components)
        return advance(product, *args, **kwargs)

    monkeypatch.setattr(prepared, "advance", read)

    def edges(graded, bodies, smoothing, entry="run"):
        getattr(scene(graded, *bodies), entry)(n_steps=1, subpixel_smoothing=smoothing, skip_preflight=True)
        c = records.pop()
        return np.asarray(c.eps if c.tensor is None else c.tensor.eps), np.asarray(c.sigma_update)

    return edges


@MESHES
@MODES
@pytest.mark.parametrize("tangent", [13., 1000.])
@pytest.mark.parametrize("bodies", [lambda s: [rod(s)], lambda s: [(BALL, 4., s)]], ids=["rod", "ball"])
def test_a_very_lossy_body_has_the_loss_of_its_cells(graded, smoothing, bodies, tangent, solve):
    """From a loss tangent of 12.8 the edges hold the lossless smoothed permittivity and the cell conductivity."""
    strong, lossless = bodies(tangent * PER_TANGENT), [(s, e, 0.) for s, e, _ in bodies(1.)]
    eps, _ = solve(graded, lossless, smoothing)
    _, sigma = solve(graded, strong, False)
    assert np.any((sigma > 0.5) & (sigma < 0.9 * sigma.max()))
    for entry in ("run", "forward"):
        found = solve(graded, strong, smoothing, entry)
        np.testing.assert_allclose(found[0], eps, rtol=1e-6, atol=0)
        np.testing.assert_allclose(found[1], sigma, rtol=0, atol=1e-6 * sigma.max())
        np.testing.assert_array_equal(found[1][sigma > 0.5], sigma[sigma > 0.5])


@MESHES
@MODES
@pytest.mark.parametrize("tangent", [13., 1000.])
def test_a_face_between_a_very_lossy_and_a_weakly_lossy_body(graded, smoothing, tangent, solve):
    """The edges inside the box that hold the strong body keep the loss of their cells."""
    bodies = slab(0.00375, (2., 0.125), inside=(4., tangent * PER_TANGENT))
    inside = np.s_[:, 1:7, 1:7, 1:5]
    eps, _ = solve(graded, [(shape, e, 0.) for shape, e, _ in bodies], smoothing)
    _, sigma = solve(graded, bodies, False)
    holds = sigma[inside] > 0.5
    assert holds[..., :3].all() and holds[:2, ..., 3].all() and not holds[2, ..., 3].any()
    for entry in ("run", "forward"):
        found = solve(graded, bodies, smoothing, entry)
        np.testing.assert_allclose(found[0][inside][holds], eps[inside][holds], rtol=1e-6, atol=0)
        np.testing.assert_array_equal(found[1][inside][holds], sigma[inside][holds])


@MESHES
@MODES
@pytest.mark.parametrize("tangent", [9., 100.])
def test_the_field_around_a_very_lossy_ball_dies_out(graded, smoothing, tangent):
    sim = scene(graded, (BALL, 4., tangent * PER_TANGENT), at=(0.001, 0.002, 0.003))
    trace = np.abs(np.asarray(sim.run(n_steps=6000, subpixel_smoothing=smoothing, skip_preflight=True).time_series))
    assert 0 < trace[-300:].max() < trace[1000:1300].max()


@MESHES
@MODES
def test_an_edge_stores_and_loses_the_mean_of_both_rules_halfway(graded, smoothing, solve):
    """The fade runs over one octave, so its middle is at a loss tangent of 6.4 times the root of 2.

    At a given electric flux an edge stores the real part of 1 / (eps - 1j * sigma * z) and loses
    the imaginary part.
    """
    sigma = 6.4 * np.sqrt(2.) * PER_TANGENT

    def reciprocal(eps, loss):
        return 1 / (eps - 1j * loss / (2 * np.pi * 5e9 * EPS_0))

    found = reciprocal(*(float(v[2, 4, 4, 3]) for v in solve(graded, slab(0.00375, inside=(4., sigma)), smoothing)))
    law = reciprocal(*crossed((0.75, 4., sigma), (0.25, 1., 0.)))
    cells = reciprocal(1 / (0.75 / 4. + 0.25), sigma)
    assert found == pytest.approx((law + cells) / 2, rel=1e-4)


@MESHES
@MODES
def test_a_very_lossy_body_leaves_the_faces_of_the_others(graded, smoothing, solve):
    weak = (layer(0., 0.00275), 4., 0.25)
    alone = solve(graded, [weak], smoothing)
    beside = solve(graded, [weak, (layer(0.0055, SIDE), 3., 100.)], smoothing)
    for a, b in zip(alone, beside, strict=True):
        np.testing.assert_allclose(b[..., :4], a[..., :4], rtol=2e-6, atol=0)
    assert crossed((0.75, 4., 0.25), (0.25, 1., 0.)) == pytest.approx((beside[0][2, 4, 4, 2], beside[1][2, 4, 4, 2]), rel=5e-5)


@MESHES
@MODES
@pytest.mark.parametrize("third", [100., 1000., 3e5])
def test_a_conductor_elsewhere_leaves_an_edge_shared_by_two_media(graded, smoothing, third, solve):
    """Loss tangents 5 and 0.5 meet inside the edge; the third body starts 1.75 mm above."""
    media = (4., 5. * PER_TANGENT), (2., 0.25 * PER_TANGENT)
    bodies = [(layer(0., 0.00375), *media[0]), (layer(0.00375, 0.0055), *media[1]), (layer(0.0065, SIDE), 3., third)]
    eps, sigma = (float(v[2, 4, 4, 3]) for v in solve(graded, bodies, smoothing))
    assert (eps, sigma) == pytest.approx(crossed((0.75, *media[0]), (0.25, *media[1])), rel=1e-3)


@MESHES
@MODES
@pytest.mark.parametrize("bodies, tangent", [
    *((ball, t) for t in (0.0001, 0.1, 1., 6., 10., 100.)), (drilled_bar, 0.00002), (drilled_bar, 10.)])
def test_no_edge_of_a_curved_lossy_body_returns_energy(graded, smoothing, bodies, tangent, solve):
    for entry in ("run", "forward"):
        assert solve(graded, bodies(tangent), smoothing, entry)[1].min() == 0.


@MESHES
@MODES
def test_gradient_inside_the_fade(graded, smoothing):
    """The solve's derivative over sigma at a loss tangent of 9 against two concrete solves."""
    def energy(sigma):
        sim = scene(graded, rod(sigma), precision="float64", pulse=GaussianPulse(f0=5e9, bandwidth=0.8))
        record = sim.forward(n_steps=104, subpixel_smoothing=smoothing, skip_preflight=True).time_series
        return jnp.sum(jnp.square(record))

    sigma = 9. * PER_TANGENT
    with jax.enable_x64():
        difference = (float(energy(sigma * 1.001)) - float(energy(sigma * 0.999))) / (0.002 * sigma)
        assert float(jax.grad(energy)(sigma)) == pytest.approx(difference, rel=1e-3, abs=0.)
    assert difference != 0
