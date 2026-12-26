"""The coefficient of a drive on an interface edge and on an edge inside the absorber."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation

EPS0 = 8.8541878128e-12


def _sim():
    return Simulation(freq_max=8e9, domain=(.008,) * 3, dx=.001,
                      cpml_layers=2, boundary="cpml")


def _solve_witness(sim, lane):
    return getattr(sim, lane)(n_steps=2, skip_preflight=True,
                             **({'compute_s_params': False} if lane == 'run' else {}))


@pytest.mark.parametrize('lane', ['run', 'forward'])
@pytest.mark.parametrize('soft', [False, True])
def test_interface_edge_coefficient(lane, soft):
    """Two of the four cells carry eps_r=4. A port loads its full edge."""
    sim = _sim()
    sim.add_material('slab', eps_r=4.)
    sim.add(Box((.004, 0, 0), (.008,) * 3), material='slab')
    pos = (.004,) * 3
    if soft:
        sim.add_source(pos, 'ez', waveform=jnp.ones_like, amplitude_kind='current')
    else:
        sim.add_port(pos, 'ez', waveform=jnp.ones_like)
    sim.add_probe(pos, 'ez')
    result = _solve_witness(sim, lane)
    dt = sim._build_grid().dt
    sigma, current = (0., 1e9) if soft else (20., 20000.)
    reference = dt * current / (2.5 * EPS0 + sigma * dt / 2)
    np.testing.assert_allclose(np.asarray(result.time_series).reshape(-1)[0],
                               reference, rtol=3e-7)


@pytest.mark.parametrize('lane', ['run', 'forward'])
def test_cpml_pad_current_matches_plain_operator(lane):
    sim = _sim()
    pos = (-.001, .004, .004)
    sim.add_port(pos, 'ez', waveform=jnp.ones_like, allow_in_absorber=True)
    sim.add_probe(pos, 'ez', allow_in_absorber=True)
    result = _solve_witness(sim, lane)
    dt = sim._build_grid().dt
    reference = dt / (EPS0 + 20 * dt / 2) * 20000
    np.testing.assert_allclose(np.asarray(result.time_series).reshape(-1)[0],
                               reference, rtol=3e-7)


@pytest.mark.parametrize('inverse', [False, True])
def test_tensor_audit_predicate_is_edge_specific(inverse):
    from rfx.core.yee import MaterialArrays
    from rfx.model.materials import with_components
    from rfx.model.source_coefficients import tensor_replaced_edges
    ones = jnp.ones((3,) * 3)
    materials = with_components(MaterialArrays(ones, 0 * ones, ones), None,
                                periodic=(False,) * 3, high_wall=(False, False, False))
    tensors = (ones, ones.at[1, 1, 1].set(.25 if inverse else 4.), ones)
    mask = tensor_replaced_edges(materials, **{
        'aniso_inv_eps' if inverse else 'aniso_eps': tensors})
    assert [int(jnp.sum(part)) for part in mask] == [0, 1, 0]
    assert bool(mask[1][1, 1, 1])
