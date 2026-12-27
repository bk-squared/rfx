"""The field source of a broadside Floquet port: every edge of one component on a periodic plane."""

from __future__ import annotations

from itertools import product
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxRefusal


class FloquetSheet(NamedTuple):
    """One field table for a whole plane; ``(i, j, k)`` is the edge that owns the table's column."""

    i: int
    j: int
    k: int
    component: str
    waveform: jnp.ndarray
    plane_axis: int

    @property
    def normal_index(self):
        return self[self.plane_axis]

    def cells(self, shape):
        return product(*((self.normal_index,) if a == self.plane_axis else range(n)
                         for a, n in enumerate(shape)))

    def section(self):
        return tuple(self.normal_index if a == self.plane_axis else slice(None)
                     for a in range(3))


def driven_edges(sources, shape):
    """Every ``(i, j, k, component)`` the sources write, a plane edge by edge."""
    return [(*cell, src.component) for src in sources
            for cell in (src.cells(shape) if isinstance(src, FloquetSheet) else ((src.i, src.j, src.k),))]


def plane_columns(sources, shape, keep=None, conformal=None):
    """The other edges of each plane, as rows for :func:`rfx.core.drives.drive_layout`.

    The source table carries the conductor weight of the owning edge. Admission holds every weight at
    one, so the shares are one; with a traced weight each edge carries the derivative of its own.
    ``conformal`` holds the open fractions: a cut edge stores that part of the same field.
    """
    rows = []
    for n, src in enumerate(sources):
        if not isinstance(src, FloquetSheet):
            continue
        own = tuple(int(v) for v in src[:3])
        cells = [cell for cell in src.cells(shape) if cell != own]
        if not cells:
            continue
        share = np.ones(len(cells))
        weight = keep[("ex", "ey", "ez").index(src.component)] if keep is not None else None
        if weight is not None and is_tracer(weight):
            share = weight[tuple(np.asarray(cells).T)] / weight[own]
        if conformal is not None:
            weight = conformal[("ex", "ey", "ez").index(src.component)]
            share = share * weight[tuple(np.asarray(cells).T)] / weight[own]
        rows.append((n, src.component, cells, share))
    return tuple(rows)


def admit_planes(sources, grid, periodic, faces, hard, keep, inverse, conformal):
    """Refuse a plane that cannot launch the same field on each of its edges."""
    from rfx.boundaries.pec import PEC_INV_THRESHOLD

    def require_clear(blocked):
        if bool(blocked):
            raise RfxRefusal("A Floquet port needs a plane without metal. Move the port away from "
                             "conductors and from edges with a reduced conductor weight.")

    for src in sources:
        if not isinstance(src, FloquetSheet):
            continue
        axis = src.plane_axis
        if not all(periodic[a] for a in range(3) if a != axis):
            raise RfxRefusal("A Floquet port needs both axes along its plane to be periodic.")
        name = "xyz"[axis]
        if name in getattr(grid, "cpml_axes", "xyz") and not (
                getattr(grid, f"pad_{name}_lo", 0) <= src.normal_index
                < grid.shape[axis] - getattr(grid, f"pad_{name}_hi", 0)):
            raise RfxRefusal("The plane of the Floquet port lies inside the absorber. Move it into the domain.")
        for side, index in (("lo", 0), ("hi", grid.shape[axis] - 1)):
            if src.normal_index == index and f"{name}_{side}" in faces:
                raise RfxRefusal("The plane of the Floquet port lies on a PEC wall. Move it into the domain.")
        c = ("ex", "ey", "ez").index(src.component)
        section = src.section()
        flags = []
        if hard is not None:
            flags.append(jnp.any(hard[c][section]))
        if keep is not None:
            flags.append(jnp.any(keep[c][section] != 1))
        if inverse is not None:
            flags.append(jnp.any(inverse[c][section] < PEC_INV_THRESHOLD))
        elif conformal is not None:
            flags.append(jnp.any(conformal[c][section] == 0))
        if flags:
            traced_check("Floquet port", "clear plane", require_clear,
                         jnp.any(jnp.stack(flags)), ordered=True)
