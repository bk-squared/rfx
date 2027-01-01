"""Prepare only the declared NTFF projections, one face at a time."""

import jax.numpy as jnp
import numpy as np

from rfx.grid import C0
from rfx.measurement.dft import phase
from rfx.measurement.farfield import ETA_0, _direction_basis, _face_geometry, _surface_currents


def setup_bytes(box, grid, nf, nd, itemsize):
    """Extra array storage during setup, in addition to all final weights.

    One complex128 face, a cast and a transfer buffer can coexist. Allow
    for the phase and its argument, real dot products, two faces of geometry
    during iteration, graded edges, direction bases and current maps.
    This estimates arrays, excluding runtime and compiler allocations.
    """
    x, y, z = box.i_hi - box.i_lo, box.j_hi - box.j_lo, box.k_hi - box.k_lo
    cells = max(x*y, x*z, y*z)
    entries = nf * nd * cells
    face = entries * 8 * (16 + 2 * itemsize)
    phase_work = entries * (2 * 16 + 8)
    axes = sum(len(axis) + 1 for axis in
               (getattr(grid, name, None) for name in ('dx_arr', 'dy_arr', 'dz'))
               if axis is not None)
    geometry = 8 * (16 * cells + 4 * axes)
    basis_and_stamps = 8 * (64 * nd + 64 * nf + 64)
    return int(face + phase_work + geometry + basis_and_stamps)


def _face_weights(axis, sign, positions, area, basis, k, stamps, dtype, *, host=False):
    radial, th, ph = basis
    unit_j, unit_m = _surface_currents(np.eye(4), axis, sign)
    theta_map = -(ph @ unit_m.T + ETA_0 * (th @ unit_j.T))
    phi_map = th @ unit_m.T - ETA_0 * (ph @ unit_j.T)
    angular = np.stack((theta_map, phi_map), axis=-1)
    dot = radial @ positions.T
    kernel = np.exp(1j * k[:, None, None] * dot[None])
    kernel *= (1j * k / (4 * np.pi))[:, None, None]
    weights = kernel[..., None, None] * angular[None, :, None]
    weights *= np.broadcast_to(area, (len(positions),))[None, None, :, None, None]
    weights *= stamps[:, None, None, :, None]
    if host:
        return np.asarray(weights, dtype=dtype)
    return jnp.asarray(weights, dtype=dtype).block_until_ready()


def projection_weights(box, grid, bins, directions, dtype, *, host=False):
    frequencies = np.asarray([box.freqs[int(i)] for i in bins], dtype=np.float64)
    k = 2 * np.pi * frequencies / C0
    basis = _direction_basis(directions[:, 0], directions[:, 1])
    e, h = (np.asarray(phase(0, frequencies, grid.dt, kind, dtype=dtype)) / float(grid.dt)
            for kind in ('E', 'H'))
    stamps = np.stack((e, e, h, h), axis=-1)
    return tuple(_face_weights(axis, sign, positions, area, basis, k, stamps, dtype, host=host)
                 for _, axis, sign, positions, area in _face_geometry(box, grid))
