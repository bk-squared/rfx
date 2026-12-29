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


def mask_support(shape, masks, periodic=(False,) * 3, *, high_wall, weights=None, shares=()):
    """Bound the final edge weights, including wall, seam and pin transfers."""
    if weights is not None:
        if any(w is None for w in weights):
            return full_box(shape)
        leaves = jax.tree.leaves(weights)
        if all(not isinstance(w, jax.core.Tracer) and getattr(w, "is_fully_addressable", True)
               for w in leaves):
            reach = [np.zeros(n, bool) for n in shape]
            with jax.ensure_compile_time_eval():
                for w in leaves:
                    for axis, indices in enumerate(reach):
                        indices |= np.asarray(w.any(axis=tuple(i for i in range(3) if i != axis)))
            return _bounds(reach, shape)
    box = masks.box if isinstance(masks, PoleMasks) else _incident_box(shape, masks, periodic, high_wall)
    if not shares or box == full_box(shape):
        return box
    bounds = box.bounds
    for _, pin, destination in shares:
        if all(lo <= i < hi for (lo, hi), i in zip(box.bounds, pin)):
            bounds = tuple((min(lo, i), max(hi, i + 1)) for (lo, hi), i in zip(bounds, destination))
    return PoleBox(bounds, tuple(shape))


def _incident_box(shape, masks, periodic, high_wall):
    """Project cell masks when edge values are traced or live on separate slabs."""
    from rfx.core.yee import _material_wall_view, _walls_off_periodic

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
    for occupied, wrap in zip(reach, periodic):
        last = occupied[-1]
        occupied[1:] |= occupied[:-1].copy()
        if wrap:
            occupied[0] |= last
    return _bounds(reach, shape)


def _bounds(reach, shape):
    bounds = []
    for occupied in reach:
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


def _moving_bounds(grid, sim, axis, shapes, wrap):
    """The ith interior centre is at least (i + 1/2) minimum widths from zero.

    Include the next edge and allow for rounding at the final cell.
    A drawn domain face can follow the realized wall past its declaration.
    """
    from rfx._internal._grid_metric import node_tie_tol

    _, n, pad, _ = grid._axis_layout(axis)
    floor = getattr(sim, '_dt_min_cell', None)
    if wrap or floor is None or getattr(sim, '_dt_pin', None) is None:
        return 0, n
    lo = min(body.corner_lo[axis] for body in shapes)
    hi = max(body.corner_hi[axis] for body in shapes)
    length = grid.domain[axis]
    if length is None or hi >= length - node_tie_tol(length, length, np.float32):
        return 0, n
    return (pad if lo >= 0 else 0,
            min(n, pad + int(np.ceil(max(0., hi) / (floor * (1 - 1e-9)))) + 1))


def _through_absorber(box, nominal, moving, grid):
    """Widen bounds to the end of the pad at each absorbing face that a body can reach.

    The two cells at a high face include the node that a box ending there leaves to the pad rule. On a
    ``moving`` axis ``box`` holds the largest high bound, but no low one: the body reaches the low face
    when the first interior cell grows, which only a declared window rules out.
    """
    from rfx.model.graded_admission import traced_cell_mask

    bounds = []
    for i, ((lo, hi), (first, _), n, a) in enumerate(zip(box.bounds, nominal.bounds, box.domain_shape, "xyz")):
        pad_lo, pad_hi = getattr(grid, f"pad_{a}_lo"), getattr(grid, f"pad_{a}_hi")
        moves = traced_cell_mask(grid, i) if i in moving else None
        grows = i in moving and (moves is None or bool(moves[pad_lo]))
        bounds.append((0 if pad_lo and (grows or first <= pad_lo) else lo,
                       n if pad_hi and hi >= n - pad_hi - 1 else hi))
    return PoleBox(tuple(bounds), box.domain_shape)


def traced_support(spec, shapes, grid, periodic, sim, *, continued=False):
    """Size a traced box on the host mesh, checking live cell coverage once.

    ``continued`` says that the masks run on through the absorber.
    """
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
    moving = []
    with jax.ensure_compile_time_eval():
        if hasattr(grid, 'dx_arr'):
            concrete = {}
            for i, store in enumerate(('dx_arr', 'dy_arr', 'dz')):
                exact = grid._axis_exact(i)
                if exact is not None:
                    concrete[store] = jnp.asarray(exact, dtype=grid._axis_store(i).dtype)
                elif isinstance(grid._axis_store(i), jax.core.Tracer):
                    moving.append(i)
            mesh = host_nominal_grid(grid._replace(**concrete))
            if any(len(mesh._axis_store(i)) != n for i, n in enumerate(grid.shape)):
                return spec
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
        if not nominal or any(isinstance(m, jax.core.Tracer) or not np.any(np.asarray(m))
                              for m in nominal):
            return spec
        box = drawn = mask_support(grid.shape, nominal, periodic, high_wall=(False,) * 3)
        if moving and box != full_box(grid.shape):
            bounds = list(box.bounds)
            for i in moving:
                bounds[i] = _moving_bounds(grid, sim, i, shapes, periodic[i])
            box = PoleBox(tuple(bounds), tuple(grid.shape))
        if continued:
            box = _through_absorber(box, drawn, moving, grid)
    if box == full_box(grid.shape) or 0 in box.shape:
        return spec

    def check(escaped):
        if bool(escaped):
            raise ValueError("Traced dispersive cells exceed the allocated pole extent.")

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


def traced_supports(sim, sections, grid, debye_spec, lorentz_spec):
    """Both pole families on the support of the bodies that declare them."""
    def support(spec, family):
        bodies = [e.shape for e in sections if getattr(sim._resolve_material(e.material_name), family)]
        return traced_support(spec, bodies, grid, sim._periodic_flags(), sim, continued=family == "debye_poles")

    return support(debye_spec, "debye_poles"), support(lorentz_spec, "lorentz_poles")
