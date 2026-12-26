"""Unit tests for `kottke_inv_eps_from_occupancy`.

The function maps a continuous-fill PEC occupancy field to an
inverse-permittivity tensor for ``update_e_aniso_inv`` — the AD-traceable
analogue of the ``pec_shapes`` branch in ``compute_inv_eps_tensor_diag``.
Since #1197 it is the lattice ownership contract's own edge rule
(the product of ``1 - o`` over its four cells): an edge is conductor to the degree the
cells sharing it are occupied. These tests verify:

  1. Limit cases — pure vacuum (occ=0) gives 1/ε background; pure PEC
     (occ=1) gives 0.
  2. Binary occupancy reproduces ``realized_pec_edge_masks`` exactly, and
     a half-filled step cell sits strictly between the two binary answers
     without touching the first air cell beyond it.
  3. Baseline integration — an ``aniso_inv_eps_baseline`` is scaled by the
     keep factor ``1 - M_c`` so dielectric and PEC stack.
  4. AD: gradient flows through occupancy without NaN.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.grid import Grid
from rfx.geometry.smoothing import kottke_inv_eps_from_occupancy


def _grid(nx=8, ny=8, nz=8, dx=1e-4):
    return Grid(
        freq_max=1e9,
        domain=(nx * dx, ny * dx, nz * dx),
        dx=dx,
        cpml_layers=0,
    )


def test_pure_vacuum_gives_inverse_background():
    """occ ≡ 0 everywhere → inv_xx = inv_yy = inv_zz = 1/ε_bg."""
    grid = _grid()
    occ = jnp.zeros(grid.shape, dtype=jnp.float32)
    inv_xx, inv_yy, inv_zz = kottke_inv_eps_from_occupancy(
        grid, occ, background_eps=4.0
    )
    expected = 1.0 / 4.0
    assert jnp.allclose(inv_xx, expected, rtol=1e-3, atol=1e-3)
    assert jnp.allclose(inv_yy, expected, rtol=1e-3, atol=1e-3)
    assert jnp.allclose(inv_zz, expected, rtol=1e-3, atol=1e-3)


def test_pure_pec_gives_near_zero_inv_eps():
    """occ ≡ 1 everywhere → every edge is incident to an occupied cell, so
    every inv component is exactly 0 (the bound below is slack)."""
    grid = _grid()
    occ = jnp.ones(grid.shape, dtype=jnp.float32)
    inv_xx, inv_yy, inv_zz = kottke_inv_eps_from_occupancy(
        grid, occ, background_eps=2.0
    )
    assert jnp.all(inv_xx < 1e-9)
    assert jnp.all(inv_yy < 1e-9)
    assert jnp.all(inv_zz < 1e-9)


def test_binary_occupancy_reduces_to_the_hard_edge_rule():
    """#1197: at binary occupancy the tensor's zeros ARE the lattice
    ownership contract's PEC edges (``realized_pec_edge_masks``, §1.2), and
    everything else is the background. A 12-edge box in the middle of the
    grid, so every component and every face/edge/corner incidence is hit.
    The replaced builder wrote inv = 0 one cell past the occupancy in every
    direction (a six-neighbour dilation) and moved a cavity's TM110 by
    -3.5 % on a binary slab; this pins the limit that stops that."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    grid = _grid()
    occ = np.zeros(grid.shape, dtype=np.float32)
    occ[2:5, 3:6, 1:4] = 1.0
    inv = kottke_inv_eps_from_occupancy(grid, jnp.asarray(occ), background_eps=1.0)
    hard = realized_pec_edge_masks(occ.astype(bool), [], [], periodic=(False, False, False))
    for comp, want in zip(inv, hard):
        z = np.asarray(comp) == 0.0
        assert np.array_equal(z, np.asarray(want)), int((z != np.asarray(want)).sum())
        assert np.allclose(np.asarray(comp)[~z], 1.0)


def test_periodic_seam_edges_follow_the_run_flags():
    """A conductor on the last x plane of a periodic-x run shorts the Ey/Ez
    edges on the x = 0 plane too (the wrap seam); non-periodic leaves them
    air. The builder must get the run's flags: it used to read a ``periodic``
    attribute ``Grid`` does not have and was non-periodic always, which left
    a slit in the conductor at the seam on the tensor lane while the plain
    lane and the hard rule shorted it."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    grid = _grid()
    nx = grid.shape[0]
    occ = np.zeros(grid.shape, dtype=np.float32)
    occ[nx - 1, :, :] = 1.0
    for periodic in ((True, False, False), (False, False, False)):
        inv = kottke_inv_eps_from_occupancy(grid, jnp.asarray(occ), background_eps=1.0, periodic=periodic)
        hard = realized_pec_edge_masks(occ.astype(bool), [], [], periodic=periodic)
        for comp, want in zip(inv, hard):
            assert np.array_equal(np.asarray(comp) == 0.0, np.asarray(want)), periodic
        seam_ey = np.asarray(inv[1])[0, :, :]
        assert (seam_ey.max() == 0.0) if periodic[0] else (seam_ey.min() == 1.0), periodic


def test_half_fill_step_is_between_the_two_binary_answers():
    """A half-filled cell at the step is a lossless interpolation: every
    component strictly between the all-air and all-metal values, the
    tangential edges on the plane INSIDE the step already fully metal, and
    the first air cell beyond the step untouched (that last one is the
    dilation defect of #1197 made impossible)."""
    grid = _grid()
    nx, ny, nz = grid.shape
    occ = np.zeros(grid.shape, dtype=np.float32)
    occ[:, ny // 2:, :] = 1.0
    occ[:, ny // 2 - 1, :] = 0.5
    inv_xx, inv_yy, inv_zz = kottke_inv_eps_from_occupancy(grid, jnp.asarray(occ), background_eps=1.0)
    j = ny // 2 - 1
    for comp in (inv_xx, inv_yy, inv_zz):
        a = np.asarray(comp)
        assert np.allclose(a[:, ny // 2 + 1:, :], 0.0)
        assert np.allclose(a[:, :j, :], 1.0)
        v = a[2:nx - 2, j, 2:nz - 2]
        assert np.all(v > 0.0) and np.all(v < 1.0), (float(v.min()), float(v.max()))
    assert np.allclose(np.asarray(inv_yy)[2:nx - 2, j, 2:nz - 2], 0.5 ** 4, atol=1e-6)
    assert np.allclose(np.asarray(inv_xx)[2:nx - 2, ny // 2, 2:nz - 2], 0.0)


def test_baseline_min_preserves_dielectric_outside():
    """When a baseline aniso_inv_eps is provided, cells with occ=0
    inherit the baseline (dielectric stays); cells with occ=1 get 0
    (PEC overrides dielectric)."""
    grid = _grid()
    nx, ny, nz = grid.shape
    occ = np.zeros(grid.shape, dtype=np.float32)
    occ[:, ny // 2:, :] = 1.0
    occ_jax = jnp.asarray(occ)
    DIELECTRIC_INV_EPS = 0.25
    baseline = (
        jnp.full(grid.shape, DIELECTRIC_INV_EPS, dtype=jnp.float32),
        jnp.full(grid.shape, DIELECTRIC_INV_EPS, dtype=jnp.float32),
        jnp.full(grid.shape, DIELECTRIC_INV_EPS, dtype=jnp.float32),
    )
    inv_xx, _, _ = kottke_inv_eps_from_occupancy(
        grid, occ_jax, aniso_inv_eps_baseline=baseline,
    )
    assert jnp.allclose(inv_xx[:, 1:ny // 2 - 2, :], DIELECTRIC_INV_EPS, atol=1e-3)
    assert jnp.allclose(inv_xx[:, ny // 2 + 1:, :], 0.0, atol=1e-3)


def test_ad_traceable_no_nan():
    """jax.grad through the cost function returns finite gradients."""
    grid = _grid(nx=4, ny=4, nz=4)
    nx, ny, nz = grid.shape

    def cost(occ_flat):
        occ = occ_flat.reshape(nx, ny, nz)
        ix, iy, iz = kottke_inv_eps_from_occupancy(grid, occ)
        return jnp.sum(ix + iy + iz)

    occ0 = jnp.full(nx * ny * nz, 0.5, dtype=jnp.float32)
    g = jax.grad(cost)(occ0)
    assert jnp.all(jnp.isfinite(g)), "AD produced NaN/Inf"


def test_occupancy_floor_is_vacuum_and_has_zero_gradient():
    grid = _grid(nx=4, ny=4, nz=4)
    threshold = 1e-3

    def sample(value):
        occupancy = jnp.full(grid.shape, value, dtype=jnp.float32)
        return kottke_inv_eps_from_occupancy(grid, occupancy)[0][2, 2, 2]

    for value in (threshold / 2, threshold * 1.5):
        actual = float(sample(value))
        gradient = float(jax.grad(sample)(value))
        expected = 1. if value < threshold else (1. - value) ** 4
        expected_gradient = 0. if value < threshold else -4. * (1. - value) ** 3
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("density", [.9, .98, .99, .995])
def test_nearly_full_metal_keeps_its_remainder_and_slope(density):
    """Four cells of one density x leave (1 - x)^4 of the edge, with slope -4 (1 - x)^3, in single precision."""
    grid = _grid(4, 4, 4)
    rest = 1. - np.float64(np.float32(density))
    for c in range(3):
        value, slope = jax.value_and_grad(lambda x: kottke_inv_eps_from_occupancy(
            grid, jnp.full(grid.shape, x, jnp.float32))[c][2, 2, 2])(jnp.float32(density))
        assert float(value) == pytest.approx(rest**4, rel=1e-6)
        assert float(slope) == pytest.approx(-4 * rest**3, rel=1e-6)
