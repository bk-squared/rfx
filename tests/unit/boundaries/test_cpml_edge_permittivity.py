"""An absorber given only the materials corrects an edge with the permittivity that the E update steps it with."""
import jax
import jax.numpy as jnp
import numpy as np

from rfx.boundaries.cpml import apply_cpml_e, apply_cpml_h, init_cpml
from rfx.boundaries.pec import apply_pec
from rfx.core.yee import MaterialArrays, init_state
from rfx.grid import Grid
from rfx.stepping.yee import update_e, update_h


def test_a_dielectric_step_that_runs_into_the_absorber_does_not_make_the_field_grow():
    dx = 1e-3
    grid = Grid(freq_max=15e9, domain=(.012, .012, .012), dx=dx, cpml_layers=8, cpml_axes="x",
                pec_faces={"y_lo", "y_hi", "z_lo", "z_hi"})
    eps = np.ones(grid.shape, np.float32)
    eps[:, :6] = 10.
    materials = MaterialArrays(jnp.asarray(eps), jnp.zeros(grid.shape), jnp.ones(grid.shape))
    params, psi = init_cpml(grid)
    walls = (False, True, True)
    source = tuple(n // 2 for n in grid.shape)

    def step(carry, n):
        state, psi = carry
        state = update_h(state, materials, grid.dt, dx, high_wall=walls)
        state, psi = apply_cpml_h(state, params, psi, grid, "x", materials=materials)
        state = update_e(state, materials, grid.dt, dx, high_wall=walls)
        state, psi = apply_cpml_e(state, params, psi, grid, "x", materials=materials)
        state = apply_pec(state, axes="yz")
        drive = jnp.exp(-((n - 60.) / 15.) ** 2) * jnp.sin(.3 * n)
        state = state._replace(ez=state.ez.at[source].add(drive))
        return (state, psi), jnp.max(jnp.abs(state.ez))

    peaks = np.asarray(jax.lax.scan(step, (init_state(grid.shape), psi), jnp.arange(3000.))[1])
    assert np.isfinite(peaks).all()
    assert peaks[-300:].max() < .2 * peaks[:300].max()
