"""A drive built from raw arrays does not depend on where a periodic cell is cut.

Permittivity 1 in one half of the cell and 9 in the other along one axis: the cut and the interface in the middle are the
same place of the crystal, and an edge on either has the mean of its four cells, 5.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import EPS_0, init_materials
from rfx.grid import Grid
from rfx.simulation import make_j_source, make_port_source, make_source
from rfx.sources.sources import LumpedPort, setup_lumped_port

N, DX = 8, 1e-3


def _wave(t):
    return jnp.ones_like(t)


def _first(builder, axis, node, periodic_axes="xyz"):
    grid = Grid(20e9, (N * DX,) * 3, dx=DX, cpml_layers=0, periodic_axes=periodic_axes)
    half = (np.arange(N) >= N // 2).reshape([-1 if a == axis else 1 for a in range(3)])
    materials = init_materials(grid.shape)._replace(eps_r=jnp.asarray(np.broadcast_to(np.where(half, 9., 1.), grid.shape), jnp.float32))
    position = tuple(node * DX if a == axis else 3 * DX for a in range(3))
    if builder == "port":
        port = LumpedPort(position=position, component="ez", impedance=50., excitation=_wave)
        return grid, make_port_source(grid, port, setup_lumped_port(grid, port, materials), 2).waveform[0]
    if builder == "j":
        return grid, make_j_source(grid, position, "ez", _wave, 2, materials).waveform[0]
    return grid, make_source(grid, position, "ez", _wave, 2, materials, amplitude_kind="current").waveform[0]


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("builder", ["current", "j", "port"])
def test_the_cut_and_the_inner_interface_give_the_same_drive(builder, axis):
    np.testing.assert_allclose(_first(builder, axis, 0)[1], _first(builder, axis, N // 2)[1], rtol=1e-6)


@pytest.mark.parametrize("axis", [0, 1])
def test_a_current_on_the_cut_reads_the_mean_permittivity(axis):
    grid, first = _first("current", axis, 0)
    np.testing.assert_allclose(first, grid.dt / (5 * EPS_0) / DX**3, rtol=1e-6)
