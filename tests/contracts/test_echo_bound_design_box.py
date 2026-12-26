"""The bound of a forward run reads the design region stepped by the solver."""

import warnings

import jax
import numpy as np
import pytest

from rfx import Box, Simulation


@pytest.mark.parametrize('mesh', [{}, dict(dz_profile=np.array([.0012, .0008] + [.001] * 6))],
                         ids=['uniform', 'graded'])
def test_forward_design_box_sets_largest_index(mesh):
    """#3531: on a graded mesh the bound kept the index of the background."""
    sim = Simulation(freq_max=20e9, domain=(.012, .011, .008), dx=.001,
                     boundary='pec', **mesh)
    sim.add_material('background', eps_r=1.5, mu_r=4.)
    sim.add(Box((0., 0., 0.), (.012, .011, .008)), material='background')
    sim.add_probe((.008, .006, .004), 'ez')
    lo, hi = (.003, .003, .003), (.005, .005, .005)
    grid = sim._build_nonuniform_grid() if mesh else sim._build_realized_grid()
    bounds = sim._design_box_bounds_from_corners(grid, (lo, hi))
    shape = tuple(bounds[2 * d + 1] - bounds[2 * d] for d in range(3))
    design_eps = np.linspace(4., 9., np.prod(shape), dtype=np.float32).reshape(shape)
    expected = np.nextafter(
        np.float32(np.sqrt(np.max(design_eps) * np.float32(4.))), np.float32(np.inf))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = sim.forward(n_steps=2, design_box=(lo, hi),
                             design_eps_override=design_eps, skip_preflight=True)
    assert np.asarray(result.settling_echo_bound['n_max']).tobytes() == expected.tobytes()
    jax.clear_caches()
