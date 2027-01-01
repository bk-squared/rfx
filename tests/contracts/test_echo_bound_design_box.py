"""The bound of a forward run reads the design region stepped by the solver."""

import warnings

import jax
import jax.numpy as jnp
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


@pytest.mark.parametrize('flux', [True, False], ids=['radiated flux', 'energy'])
def test_the_graded_decay_stop_reads_the_design_region(flux):
    """A design box stops like the same cells given as materials: same step, same energies, same record."""
    from rfx._internal._uniform_specs import DesignBoxSpec
    from rfx.core.yee import init_materials
    from rfx.nonuniform import run_nonuniform_until_decay

    sim = Simulation(freq_max=20e9, domain=(.012, .011, .008), dx=.001, boundary='cpml',
                     cpml_layers=4, dz_profile=np.array([.0011, .0009] + [.001] * 6))
    grid = sim._build_nonuniform_grid()
    materials = init_materials(grid.shape)
    b = sim._design_box_bounds_from_corners(grid, ((.003, .003, .003), (.005, .005, .005)))
    eps = jnp.full(tuple(b[2 * d + 1] - b[2 * d] for d in range(3)), 9.)
    drawn = materials._replace(eps_r=materials.eps_r.at[b[0]:b[1], b[2]:b[3], b[4]:b[5]].set(eps))
    pulse = jnp.array([1., -1.] + [0.] * 998)
    cell = (grid.pad_x_lo + 8, grid.pad_y_lo + 6, grid.pad_z_lo + 4, 'ez')
    box = dict(radiated_flux_box=((.001, .001, .001), (.011, .010, .007))) if flux else {}

    def stopped(materials, **design):
        return run_nonuniform_until_decay(
            grid, materials, decay_by=.2, check_interval=20, min_steps=20, max_steps=1000, n_end=2,
            sources=[(*cell, pulse)], probes=[cell], **box, **design)

    design, solved = stopped(materials, design_box=DesignBoxSpec(b, eps)), stopped(drawn)
    stops = [r['decay_stop'].values for r in (design, solved)]
    assert [s['stop_step'] for s in stops] == [820, 820] and stops[0]['echo_tau_max_s'] == stops[1]['echo_tau_max_s']
    assert stops[0]['reached'] == pytest.approx(stops[1]['reached'], rel=1e-5)
    if not flux:
        np.testing.assert_allclose(design["decay_checks"], solved["decay_checks"], rtol=1e-5, atol=0)
    peak = np.abs(np.asarray(solved['time_series'])).max()
    np.testing.assert_allclose(design['time_series'], solved['time_series'], atol=1e-6 * peak, rtol=0)


@pytest.mark.parametrize("axis", range(3))
def test_graded_lossless_energy_is_conserved_with_held_edges(axis):
    from rfx._internal._uniform_specs import DesignBoxSpec
    from rfx.core.yee import init_materials
    from rfx.nonuniform import run_nonuniform_until_decay

    sim = Simulation(freq_max=20e9, domain=(.006,) * 3, dx=.001, cpml_layers=0,
                     boundary="pec", dz_profile=np.array([.0011, .0009] + [.001] * 4))
    grid = sim._build_nonuniform_grid()
    spec = DesignBoxSpec((2, 5) * 3, jnp.full((3,) * 3, 9.), held_edges=((axis, 3, 3, 3),))
    edge = (3, 3, 3, "e" + "xyz"[axis])
    result = run_nonuniform_until_decay(
        grid, init_materials(grid.shape), decay_by=.5, min_steps=1, check_interval=1,
        max_steps=512, n_end=1, sources=[(*edge, jnp.zeros(512).at[0].set(1.))],
        probes=[edge], design_box=spec)
    assert result["decay_stop"].values["criterion"] == "cap"
    energy = np.asarray(result["decay_checks"])[:, 1]
    assert len(energy) == 512
    np.testing.assert_allclose(energy, 1e-9, rtol=1e-5, atol=0)
