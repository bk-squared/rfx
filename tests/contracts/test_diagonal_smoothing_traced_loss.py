"""Under subpixel_smoothing=True a traced material or mesh gives the edges of the concrete one."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse
from tests._lossy_edge_scenes import MESHES, OPTIONS, PROFILE, SIDE, assembled, cells_of, edges, rod, scene, slab


def near(actual, expected, rel, inside=...):
    """Compare (eps, sigma) of two builds within rel of each component's largest value."""
    for got, reference in zip(actual, expected, strict=True):
        assert (got is None) == (reference is None)
        for a, b in zip(got or (), reference or (), strict=True):
            a, b = np.asarray(a)[inside], np.asarray(b)[inside]
            assert np.isfinite(a).all() and np.isfinite(b).all()
            np.testing.assert_allclose(a, b, rtol=0, atol=rel * np.max(np.abs(b)))


TRACED = pytest.mark.parametrize("bodies", [
    pytest.param(lambda s: [rod(s)], id="rod"),
    pytest.param(lambda s: slab(0.00375, (4., s), inside=(4., s)), id="one-tracer-twice"),
    pytest.param(lambda s: slab(0.00375, (4., 0.125), inside=(4., s)), id="shared-permittivity"),
    pytest.param(lambda s: [(Box((0.,) * 3, (SIDE,) * 3), 2., 0.05), rod(s)], id="rod-in-a-lossy-host"),
])


@MESHES
@TRACED
def test_traced_conductivity(graded, bodies):
    """A traced conductivity gives the edges of the concrete one, beside another lossy medium too."""
    grid = scene(graded, *bodies(0.25))._build_realized_grid()
    cells = cells_of(lambda sigma: scene(graded, *bodies(sigma)))

    def build(sigma):
        return edges(scene(graded, *bodies(sigma)), grid, cells(sigma))

    batch = jax.vmap(build)(jnp.array([0.25, 25.]))
    for traced, sigma in ((jax.jit(build)(0.25), 0.25),
                          (jax.jvp(build, (0.25,), (1.,))[0], 0.25),
                          (jax.tree.map(lambda a: a[0], batch), 0.25),
                          (jax.tree.map(lambda a: a[1], batch), 25.)):
        near(traced, build(sigma), 5e-5)


@MESHES
def test_two_traced_conductivities_from_zero(graded):
    """At zero loss the derivative is the share that a small conductivity takes on every edge."""
    grid = scene(graded, *slab(0.00375, (2., 0.125)))._build_realized_grid()
    cells = cells_of(lambda sigma: scene(graded, *slab(0.00375, (2., sigma / 2), inside=(4., sigma))))

    def build(lower, upper):
        return edges(scene(graded, *slab(0.00375, (2., upper), inside=(4., lower))), grid, cells(lower))

    (eps, sigma), (_, slope) = jax.jvp(build, (0., 0.), (1., 0.5))
    lossless, _ = build(0., 0.)
    _, small = build(1e-3, 0.5e-3)
    assert not np.any(np.asarray(sigma))
    near((eps,), (lossless,), 1e-6)
    near((slope,), ([1e3 * np.asarray(s) for s in small],), 1e-4)


@MESHES
def test_traced_permittivity_carries_the_same_loss(graded):
    def bodies(eps_r, sigma):
        return scene(graded, (Box((0.,) * 3, (SIDE,) * 3), 2., 0.05), rod(sigma, eps_r))

    grid, cells = bodies(4., 0.25)._build_realized_grid(), assembled(bodies(4., 0.25))

    def build(eps_r, sigma):
        return edges(bodies(eps_r, sigma), grid, cells)

    concrete = build(4., 0.25)
    for traced in (jax.jit(lambda e: build(e, 0.25))(4.), jax.jit(build)(4., 0.25)):
        near(traced, concrete, 5e-5)


def test_traced_mesh_carries_the_same_loss():
    """The mesh is a design variable, alone and together with the conductivity."""
    bodies = slab(0.00335, (2., 0.125))
    cells = assembled(scene(True, *bodies))

    def build(profile, sigma):
        sim = scene(True, *slab(0.00335, (2., 0.125), inside=(4., sigma)), profile=profile)
        return edges(sim, sim._build_nonuniform_grid(), cells)

    concrete = build(PROFILE, 0.25)
    widths = jnp.asarray(PROFILE)
    for traced in (jax.jit(lambda w: build(w, 0.25))(widths), jax.jit(build)(widths, 0.25)):
        near(traced, concrete, 1e-4, inside=(slice(1, 7),) * 3)


@MESHES
@pytest.mark.parametrize("sigma,host", [(0.025, None), (1.25, None), (0.25, 0.05)],
                         ids=["weak", "strong", "beside-a-lossy-host"])
def test_gradient_over_both_properties(graded, sigma, host):
    """The solve's derivative over sigma against two concrete solves, and a finite one over eps_r."""
    def energy(sigma, eps_r):
        outside = [] if host is None else [(Box((0.,) * 3, (SIDE,) * 3), 2., host)]
        sim = scene(graded, *outside, rod(sigma, eps_r), pulse=GaussianPulse(f0=5e9, bandwidth=0.8))
        return jnp.sum(jnp.square(sim.forward(n_steps=104, **OPTIONS).time_series))

    step = 0.01 * sigma
    by_sigma, by_eps = jax.grad(energy, argnums=(0, 1))(sigma, 4.)
    difference = (float(energy(sigma + step, 4.)) - float(energy(sigma - step, 4.))) / (2 * step)
    assert np.isfinite(by_eps) and by_eps != 0
    assert difference != 0
    assert float(by_sigma) == pytest.approx(difference, rel=5e-3, abs=0.)
