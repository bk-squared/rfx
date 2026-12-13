"""Static extent of the polarization carry on the realized Yee edges."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@jax.tree_util.register_static
@dataclass(frozen=True)
class PoleBox:
    """Half-open bounds in the field arrays, independent of pole strength."""

    bounds: tuple
    domain_shape: tuple

    @property
    def slices(self):
        return tuple(slice(lo, hi) for lo, hi in self.bounds)

    @property
    def shape(self):
        return tuple(hi - lo for lo, hi in self.bounds)

def full_box(shape):
    return PoleBox(tuple((0, int(n)) for n in shape), tuple(shape))


def mask_support(shape, masks, periodic=(False,) * 3, *, high_wall):
    """Project the union of incident cells onto each axis.

    Every occupied cell reaches its own index and the next index on
    each transverse axis. Positive graded widths change the fractions
    but not this union over all three components.
    """
    from rfx.core.yee import _material_wall_view, _walls_off_periodic

    if isinstance(masks, PoleMasks):
        return masks.box
    masks = masks if isinstance(masks, (tuple, list)) else (masks,)
    reach = [np.zeros(n, bool) for n in shape]
    for mask in masks:
        if (mask is None or isinstance(mask, jax.core.Tracer)
                or not getattr(mask, 'is_fully_addressable', True)):
            return full_box(shape)
        cells = _material_wall_view(np.asarray(mask, bool)[:shape[0]], _walls_off_periodic(high_wall, periodic),
                                    array_module=np)
        for axis, indices in enumerate(reach):
            indices |= cells.any(axis=tuple(i for i in range(3) if i != axis))
    bounds = []
    for occupied, wrap in zip(reach, periodic):
        last = occupied[-1]
        occupied[1:] |= occupied[:-1].copy()
        if wrap:
            occupied[0] |= last
        rows = np.flatnonzero(occupied)
        bounds.append((int(rows[0]), int(rows[-1]) + 1) if rows.size else (0, 0))
    return PoleBox(tuple(bounds), tuple(shape))


@jax.tree_util.register_pytree_node_class
class PoleMasks(list):
    """Live traced masks with a fixed allocation checked at assembly."""

    def __init__(self, masks, box):
        super().__init__(masks)
        self.box = box

    def tree_flatten(self):
        return tuple(self), self.box

    @classmethod
    def tree_unflatten(cls, box, children):
        return cls(children, box)


def traced_support(spec, shapes, grid, periodic, sim):
    """Size a traced box on the host mesh, checking live cell coverage once."""
    from rfx._traced_check import host_callbacks_admitted, traced_check
    from rfx.geometry.csg import Box
    from rfx.geometry.rasterize_grid import (
        _material_cell_mask, coords_from_nonuniform_grid, coords_from_uniform_grid,
        centres_from_nonuniform_grid, centres_from_uniform_grid,
        cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid, volume_domain_faces,
    )
    from rfx.model.graded_grid import host_nominal_grid

    if spec is None or not any(isinstance(m, jax.core.Tracer) for m in spec[1]):
        return spec
    if not host_callbacks_admitted() or any(
            not isinstance(body, Box) or any(isinstance(v, jax.core.Tracer)
            for v in (*body.corner_lo, *body.corner_hi)) for body in shapes):
        return spec
    with jax.ensure_compile_time_eval():
        if hasattr(grid, 'dx_arr'):
            declared = dict(grid.nominal_cells or {})
            for axis in 'xyz':
                profile = getattr(sim, f'_d{axis}_profile', None)
                if profile is not None and not isinstance(profile, jax.core.Tracer):
                    declared.setdefault(axis, profile)
            mesh = host_nominal_grid(grid._replace(nominal_cells=declared))
            coords = coords_from_nonuniform_grid(mesh)
            sizes = cell_sizes_from_nonuniform_grid(mesh)
            centres = centres_from_nonuniform_grid(mesh, coords)
        else:
            mesh = grid
            coords = coords_from_uniform_grid(mesh)
            sizes = cell_sizes_from_uniform_grid(mesh)
            centres = centres_from_uniform_grid(mesh)
        nominal = [_material_cell_mask(body, coords, centres, grid=mesh,
                   cell_sizes=sizes, domain_faces=volume_domain_faces(mesh), refuse_empty=False)
                   for body in shapes]
        if any(isinstance(m, jax.core.Tracer) for m in nominal):
            return spec
        box = mask_support(grid.shape, nominal, periodic, high_wall=(False,) * 3)
    if box == full_box(grid.shape) or 0 in box.shape:
        return spec

    def check(escaped):
        if bool(escaped):
            raise ValueError("Traced dispersive cells leave the nominal pole box. "
                             "Supply nominal_profiles matching the realized mesh.")

    poles, masks = spec
    union = masks[0]
    for mask in masks[1:]:
        union = union | mask
    outside = jnp.asarray(False)
    for axis, ((lo, hi), wrap) in enumerate(zip(box.bounds, periodic)):
        n = grid.shape[axis]
        if (lo, hi) == (0, n):
            continue
        projected = jnp.any(union, axis=tuple(i for i in range(3) if i != axis))
        stop = hi if hi == n and not wrap else hi - 1
        outside |= jnp.any(projected[:lo]) | jnp.any(projected[stop:])
    traced_check('dispersive material', 'pole extent', check, outside)
    return poles, PoleMasks(masks, box)
