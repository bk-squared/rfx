"""Physical-field reconstruction for oblique Bloch measurements."""

from typing import NamedTuple

import jax.numpy as jnp


class ObliquePhase(NamedTuple):
    """Phase of P at integer transverse indices, including periodic images."""

    k_t: float
    axis: int
    spacing: float
    image: int = 0

    def factor(self, indices):
        return jnp.exp(-1j * self.k_t * indices * self.spacing)

    def physical_plane(self, value, normal, index, region):
        if normal == self.axis:
            indices = index + self.image
        else:
            dim = self.axis - int(normal < self.axis)
            start = 0 if region is None else region[2 * dim]
            indices = start + jnp.arange(value.shape[dim])
            if dim == 0:
                indices = indices[:, None]
        return jnp.real(value * self.factor(indices))


def oblique_phase(cfg, grid):
    axis = cfg.transverse_axis
    return ObliquePhase(cfg.k_transverse, "xyz".index(axis), float(grid.cells(axis)[0]))


def reconstruct_oblique_physical(sim_result, tfsf_cfg, grid, probes):
    """convert the complex Bloch envelope P back to the physical real field
    ``Re(P·exp(-j k_t·x_t))`` for the oblique-periodic path.

    Reconstructs the final ``state`` (per-cell transverse phase ramp along the
    periodic axis) and point-probe ``time_series`` (fixed phase at each probe's
    declared transverse cell, one period on at the upper face). Plane and flux samples use the same phase before their DFT.
    The sign convention is
    ``cfg.k_transverse`` — the same one the 2D-aux injection and the hand-rolled
    acceptance tests use (``exp(-1j·k_transverse·y)``).
    """
    phase = oblique_phase(tfsf_cfg, grid)
    taxis = phase.axis
    n_t = grid.shape[taxis]
    ramp = phase.factor(jnp.arange(n_t))

    new_state = sim_result.state
    if new_state is not None and jnp.iscomplexobj(new_state.ex):
        shp = [1, 1, 1]
        shp[taxis] = n_t
        ramp3 = ramp.reshape(shp)
        new_state = new_state._replace(**{
            f: jnp.real(getattr(new_state, f) * ramp3)
            for f in ("ex", "ey", "ez", "hx", "hy", "hz")
        })

    new_ts = sim_result.time_series
    if new_ts is not None and jnp.iscomplexobj(new_ts):
        if probes:
            idxs = jnp.array([(p.i, p.j, p.k)[taxis] + p.image[taxis] for p in probes])
            new_ts = jnp.real(new_ts * phase.factor(idxs)[None, :])
        else:
            new_ts = jnp.real(new_ts)

    return sim_result._replace(state=new_state, time_series=new_ts)
