"""Physical-field reconstruction for oblique Bloch measurements."""

from typing import NamedTuple

import jax.numpy as jnp


class ObliquePhase(NamedTuple):
    """Phase of P at integer transverse indices, including periodic images.

    ``second`` holds (wavenumber, axis, spacing) of the other transverse axis when both carry a phase.
    """

    k_t: float
    axis: int
    spacing: float
    image: int = 0
    second: tuple | None = None

    @property
    def tilts(self):
        first = (self.k_t, self.axis, self.spacing)
        return (first,) if self.second is None else (first, self.second)

    def physical_plane(self, value, normal, index, region):
        for k_t, axis, spacing in self.tilts:
            if normal == axis:
                indices = index + self.image
            else:
                dim = axis - int(normal < axis)
                start = 0 if region is None else region[2 * dim]
                indices = start + jnp.arange(value.shape[dim])
                if dim == 0:
                    indices = indices[:, None]
            value = value * _factor(k_t, indices, spacing)
        return jnp.real(value)


def _factor(k_t, indices, spacing):
    return jnp.exp(-1j * k_t * indices * spacing)


def oblique_phase(cfg, grid):
    waves = (((cfg.transverse_axis, cfg.k_transverse),) if cfg.azimuth is None
             else (("y", cfg.azimuth.k_y), ("z", cfg.azimuth.k_z)))
    first, *second = ((k, "xyz".index(axis), float(grid.cells(axis)[0])) for axis, k in waves)
    return ObliquePhase(*first, second=second[0] if second else None)


def reconstruct_oblique_physical(sim_result, tfsf_cfg, grid, probes):
    """convert the complex Bloch envelope P back to the physical real field
    ``Re(P·exp(-j k_t·x_t))`` for the oblique-periodic path.

    Reconstructs the final ``state`` (per-cell transverse phase ramp along each
    tilted axis) and point-probe ``time_series`` (fixed phase at each probe's
    declared transverse cell, one period on at the upper face). Plane and flux samples use the same phase before
    their DFT, and each DFT plane keeps the transverse wavenumbers in ``tilt``. P turns as exp(-j omega t), so a positive
    frequency of the real field holds its conjugate and the wavenumber there is ``-k_transverse``.
    The sign convention is
    ``cfg.k_transverse`` — the same one the 2D-aux injection and the hand-rolled
    acceptance tests use (``exp(-1j·k_transverse·y)``).
    """
    phase = oblique_phase(tfsf_cfg, grid)

    new_state = sim_result.state
    if new_state is not None and jnp.iscomplexobj(new_state.ex):
        ramp = 1.
        for k_t, axis, spacing in phase.tilts:
            shape = [1, 1, 1]
            shape[axis] = grid.shape[axis]
            ramp = ramp * _factor(k_t, jnp.arange(grid.shape[axis]), spacing).reshape(shape)
        new_state = new_state._replace(**{
            f: jnp.real(getattr(new_state, f) * ramp)
            for f in ("ex", "ey", "ez", "hx", "hy", "hz")
        })

    new_ts = sim_result.time_series
    if new_ts is not None and jnp.iscomplexobj(new_ts):
        if probes:
            for k_t, axis, spacing in phase.tilts:
                idxs = jnp.array([(p.i, p.j, p.k)[axis] + p.image[axis] for p in probes])
                new_ts = new_ts * _factor(k_t, idxs, spacing)[None, :]
        new_ts = jnp.real(new_ts)

    new_planes = sim_result.dft_planes
    if new_planes:
        tilt = tuple((axis, -k_t) for k_t, axis, _ in phase.tilts)
        new_planes = tuple(plane._replace(tilt=tilt) for plane in new_planes)

    return sim_result._replace(state=new_state, time_series=new_ts, dft_planes=new_planes)
