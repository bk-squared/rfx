"""Magnetic contour increments use the two cells sharing each interior face."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Simulation
from rfx.core.yee import init_materials
from rfx.model.graded_grid import make_nonuniform_grid
from rfx.sources.wire_radius import stamp_wire_radius
from tests._x64_compat import enable_x64


H = .001
RADIUS = 50e-6
PIN = (4, 4, 1)


def _increments(axis, widths, pair):
    profile = np.full(8, H)
    profile[3:5] = widths
    profiles = {("dx_profile", "dy_profile")[axis]: profile}
    grid = make_nonuniform_grid(
        (.008, .008), np.full(3, H), H, 0, dtype=pair.dtype, **profiles)
    cells = jnp.arange(grid.shape[axis]).reshape((9, 1, 1) if axis == 0 else (1, 9, 1))
    mu = jnp.broadcast_to(jnp.where(cells < 4, pair[0], pair[1]), grid.shape)
    material = init_materials(grid.shape)._replace(mu_r=mu)
    stamped = stamp_wire_radius(grid, material, "ez", RADIUS, [PIN])
    other = list(PIN)
    other[1 - axis] -= 1
    contour = stamped.mu_r_wire[axis]
    return jnp.stack((contour[PIN], contour[tuple(other)]))


@pytest.mark.parametrize("axis", [0, 1])
def test_permeability_jump_uses_graded_face_lengths(axis):
    """Use unequal cell lengths within the locally square stencil tolerance."""
    with enable_x64():
        widths = H * np.array([1 - 8e-7, 1 + 8e-7])
        pair = jnp.array([1., 4.])
        delta = 2 / np.pi * np.log(np.exp(-np.euler_gamma) * H / (np.sqrt(8) * RADIUS))
        expected = delta * widths.sum() / (widths[0] + widths[1] / 4)
        for sizes, values in ((widths, pair), (widths[::-1], pair[::-1])):
            np.testing.assert_allclose(_increments(axis, sizes, values), expected, rtol=2e-14)
        jac = jax.jacrev(lambda v: _increments(axis, widths, v))(jnp.ones(2))
        tangent = delta * widths / widths.sum()
        np.testing.assert_allclose(jac, np.stack((tangent, tangent)), rtol=2e-14)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_constant_permeability_keeps_legacy_increment_bits(dtype):
    """The homogeneous wire used the local permeability times the radius factor."""
    with enable_x64():
        pair = jnp.full(2, 2.2, dtype=dtype)
        lattice = math.exp(-np.euler_gamma) / math.sqrt(8.)
        delta = 2 / math.pi * math.log(lattice * H / RADIUS)
        expected = np.asarray(pair * delta)
        for axis in (0, 1):
            result = np.asarray(_increments(axis, [H, H], pair))
            assert result.dtype == expected.dtype
            assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("axis", [0, 1])
def test_pin_field_is_invariant_under_transverse_exchange(axis):
    """Swapping half spaces leaves a centred Ez pin unchanged at every sample."""
    point = (.008, .006, 0.)
    with enable_x64():
        sim = Simulation(domain=(.016, .012, .003), freq_max=12e9, dx=H,
                         boundary="pec", precision="float64")
        sim.add_port(point, "ez", extent=.003, radius=RADIUS, impedance=50.,
                     waveform=CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.)))
        sim.add_probe(point, "ez")
        grid = sim.freeze_mesh()
        assert grid.shape == (17, 13, 4)
        split = grid.index_of(axis, point[axis])
        cells = jnp.arange(grid.shape[axis]).reshape((17, 1, 1) if axis == 0 else (1, 13, 1))
        fields = []
        for left, right in ((1., 4.), (4., 1.)):
            mu = jnp.broadcast_to(jnp.where(cells < split, left, right), grid.shape)
            result = sim.forward(mu_r_override=mu, n_steps=16, checkpoint=False)
            fields.append(np.asarray(result.time_series[:, 0]))
        peak = np.max(np.abs(fields[0]))
        assert peak > 0
        assert np.max(np.abs(fields[1] - fields[0])) <= 64 * np.spacing(peak)
