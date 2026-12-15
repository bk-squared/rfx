"""The forward bound reads the design region stepped by the solver, on uniform and graded meshes."""

import warnings
from unittest.mock import patch

import jax
import numpy as np
import pytest

from rfx import Box, Simulation


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_forward_design_box_sets_largest_index(graded):
    """The largest index sqrt(max design eps * mu) bounds the echo delay on both meshes."""
    profile = {"dz_profile": np.array([.0012, .0008] + [.001] * 6)} if graded else {}
    sim = Simulation(freq_max=20e9, domain=(.012, .011, .008), dx=.001,
                     boundary='pec', **profile)
    sim.add_material('background', eps_r=1.5, mu_r=4.)
    sim.add(Box((0., 0., 0.), (.012, .011, .008)), material='background')
    sim.add_probe((.008, .006, .004), 'ez')
    lo, hi = (.003, .003, .003), (.005, .005, .005)
    grid = sim._build_nonuniform_grid() if graded else sim._build_realized_grid()
    b = sim._design_box_bounds_from_corners(grid, (lo, hi))
    shape = tuple(b[2 * d + 1] - b[2 * d] for d in range(3))
    design_eps = np.linspace(4., 9., np.prod(shape), dtype=np.float32).reshape(shape)
    expected = np.nextafter(
        np.float32(np.sqrt(np.max(design_eps) * np.float32(4.))), np.float32(np.inf))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = sim.forward(n_steps=2, design_box=(lo, hi),
                             design_eps_override=design_eps, skip_preflight=True)
    assert np.asarray(result.settling_echo_bound['n_max']).tobytes() == expected.tobytes()
    jax.clear_caches()



def _graded_design_scene():
    import jax.numpy as jnp

    from rfx._internal._uniform_specs import DesignBoxSpec
    from rfx.core.yee import init_materials

    sim = Simulation(freq_max=20e9, domain=(.012, .011, .008), dx=.001, boundary='cpml',
                     cpml_layers=4, dz_profile=np.array([.0011, .0009] + [.001] * 6))
    grid = sim._build_nonuniform_grid()
    materials = init_materials(grid.shape)
    b = sim._design_box_bounds_from_corners(grid, ((.003, .003, .003), (.005, .005, .005)))
    box = DesignBoxSpec(b, jnp.full(tuple(b[2 * d + 1] - b[2 * d] for d in range(3)), 9.))
    pulse = jnp.array([1., -1.] + [0.] * 598)
    source = (grid.pad_x_lo + 8, grid.pad_y_lo + 6, grid.pad_z_lo + 4, 'ez', pulse)
    return grid, materials, box, source


def test_graded_flux_stop_waits_for_design_box_echoes():
    """The low-level graded radiated-flux stop reads the design region's index, not the background's."""
    from rfx.measurement.echo_bound import realized_echo_bound
    from rfx.nonuniform import run_nonuniform_until_decay

    grid, materials, box, source = _graded_design_scene()
    stop = run_nonuniform_until_decay(grid, materials, design_box=box, decay_by=0.5, check_interval=20,
                                      min_steps=20, max_steps=600, n_end=2, sources=[source],
                                      radiated_flux_box=((.001, .001, .001), (.011, .010, .007)))['decay_stop']
    expected = realized_echo_bound(grid, materials, design_box=box)
    assert float(expected['n_max']) > 3.
    assert stop.values['echo_tau_max_s'] == float(expected['tau_max'])
    assert stop.values['stop_step'] >= min(stop.values['echo_ready_step'], 600)
    jax.clear_caches()


def test_graded_energy_stop_refuses_a_design_box():
    """The after-drive energy W does not read the design permittivity, so that stop refuses before stepping."""
    from rfx.errors import RfxRefusal
    from rfx.nonuniform import run_nonuniform_until_decay
    from rfx.stepping import graded_loop

    grid, materials, box, source = _graded_design_scene()
    with patch.object(graded_loop, '_build_nu_scan', side_effect=AssertionError('set up the time loop')), \
            pytest.raises(RfxRefusal, match="energy stop measures W from the background materials"):
        run_nonuniform_until_decay(grid, materials, design_box=box, decay_by=0.5, check_interval=20,
                                   min_steps=20, max_steps=600, n_end=2, sources=[source])
