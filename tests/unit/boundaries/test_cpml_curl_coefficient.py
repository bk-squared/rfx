"""Raw CPML entry points respect conductivity and explicit curl ownership."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.boundaries.cpml import apply_cpml_e, init_cpml
from rfx.core.yee import EPS_0, init_materials, init_state
from rfx.grid import Grid


@pytest.mark.parametrize('override', [False, True])
def test_raw_entry_uses_loss_or_explicit_curl(override):
    grid = Grid(freq_max=20e9, domain=(0.01, 0.01, 0.01), dx=1e-3, cpml_layers=2)
    state = init_state(grid.shape)
    mats = init_materials(grid.shape)
    sigma = np.float32(4 * EPS_0 / float(grid.dt))
    mats = mats._replace(sigma=jnp.full(grid.shape, sigma))
    params, psi = init_cpml(grid)
    psi = psi._replace(psi_ez_xlo=jnp.ones_like(psi.psi_ez_xlo))
    assert all(np.all(np.asarray(getattr(state, component)) == 0)
               for component in ("hx", "hy", "hz")), (
        "Zero H isolates the coefficient multiplied by stored psi"
    )
    kwargs = {}
    if override:
        kwargs = dict(e_loss=(jnp.full(grid.shape, 99.),) * 3,
                      e_curl_coeff=(jnp.full(grid.shape, 0.125),) * 3)
    out, new_psi = apply_cpml_e(state, params, psi, grid, materials=mats,
                               faces=('x_lo',), **kwargs)
    expected = (0.125 if override else float(grid.dt) / (EPS_0 + float(sigma) * float(grid.dt) / 2))
    np.testing.assert_array_max_ulp(np.asarray(out.ez[:2]),
        np.asarray(expected * np.asarray(new_psi.psi_ez_xlo), np.float32), maxulp=2)


def test_raw_inverse_entry_uses_cell_sigma_with_update_epsilon():
    grid = Grid(freq_max=20e9, domain=(0.01,) * 3, dx=1e-3, cpml_layers=2)
    state = init_state(grid.shape)
    mats = init_materials(grid.shape)._replace(
        eps_r=jnp.full(grid.shape, 4.), sigma=jnp.full(grid.shape, 10.))
    inv = (jnp.full(grid.shape, 0.5),) * 3
    params, psi = init_cpml(grid)
    psi = psi._replace(psi_ez_xlo=jnp.ones_like(psi.psi_ez_xlo))
    out, new_psi = apply_cpml_e(state, params, psi, grid, materials=mats,
                               inv_eps_r_update=inv, faces=('x_lo',))
    expected = float(grid.dt) / (2 * EPS_0 + 10. * float(grid.dt) / 2)
    np.testing.assert_array_max_ulp(np.asarray(out.ez[:2]),
        np.asarray(expected * np.asarray(new_psi.psi_ez_xlo), np.float32), maxulp=2)


def _absorbed(materials, **kwargs):
    """The correction of Ez below x_lo for a unit stored psi."""
    grid = Grid(freq_max=20e9, domain=(0.01,) * 3, dx=1e-3, cpml_layers=2)
    params, psi = init_cpml(grid)
    psi = psi._replace(psi_ez_xlo=jnp.ones_like(psi.psi_ez_xlo))
    out, _ = apply_cpml_e(init_state(grid.shape), params, psi, grid, materials=materials(grid.shape),
                          faces=('x_lo',), **{name: part(grid.shape) for name, part in kwargs.items()})
    return np.asarray(out.ez)


def test_an_inverse_permittivity_leaves_the_conductivity_of_the_edge():
    """Sigma steps from 10 to 0 S/m at one row, and the edges on that row hold 5."""
    step = lambda shape: init_materials(shape)._replace(sigma=jnp.zeros(shape).at[:, :6].set(10.0))
    ones = lambda shape: (jnp.ones(shape),) * 3
    np.testing.assert_allclose(_absorbed(step, inv_eps_r_update=ones), _absorbed(step), rtol=1e-6)


def test_materials_without_a_conductivity_are_lossless():
    given = lambda sigma: lambda shape: init_materials(shape)._replace(sigma=sigma(shape))
    np.testing.assert_array_equal(_absorbed(given(lambda shape: None)), _absorbed(given(jnp.zeros)))


def test_zero_loss_retains_inverse_material_precision():
    from tests._x64_compat import enable_x64
    with enable_x64():
        grid = Grid(freq_max=20e9, domain=(0.01,) * 3, dx=1e-3, cpml_layers=2)
        state = init_state(grid.shape)
        mats = init_materials(grid.shape)
        inv = (jnp.full(grid.shape, 1 / 3.25, dtype=jnp.float64),) * 3
        params, psi = init_cpml(grid)
        psi = psi._replace(psi_ez_xlo=jnp.full_like(psi.psi_ez_xlo, 1.2345))
        baseline, _ = apply_cpml_e(state, params, psi, grid, materials=mats,
                                   inv_eps_r_update=inv)
        explicit, _ = apply_cpml_e(state, params, psi, grid, materials=mats,
                                   inv_eps_r_update=inv,
                                   e_loss=(jnp.zeros(grid.shape, dtype=jnp.float64),) * 3)
        np.testing.assert_array_equal(explicit.ez, baseline.ez)
