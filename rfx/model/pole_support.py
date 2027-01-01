"""Static extent of the polarization carry on the realized Yee edges, and the pole terms formed on it."""
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import eager_setup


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


def coefficient_box(box):
    """The box pole coefficients are formed on; None keeps them on the whole grid."""
    if box is None or box == full_box(box.domain_shape) or 0 in box.shape:
        return None
    return box


def _pad(value, room, fill):
    """Pad by ``room``. ``jnp.pad`` would compile a value and its derivative as one program: a zero derivative then lies
    whole on every device, and the next step reads its device number to split it.
    """
    if min(min(pair) for pair in room) < 0:
        raise ValueError(f"cannot pad by negative widths {room}")
    if isinstance(value, np.ndarray):
        return np.pad(value, room, constant_values=fill)
    return jax.lax.pad(value, jnp.asarray(fill, value.dtype), [(lo, hi, 0) for lo, hi in room])


def on_grid(value, box, shape, fill=0):
    """Write a box array back to a field of this shape, ``fill`` on the rest."""
    if box is None or value.shape[-3:] == tuple(shape):
        return value
    return _pad(value, ((0, 0),) * (value.ndim - 3)
                + tuple((lo, n - hi) for n, (lo, hi) in zip(shape, box.bounds)), fill)


def on_box(value, box):
    """Read the box from a whole-grid array; an array already on the box is unchanged."""
    if box is None or value.shape[-3:] == box.shape:
        return value
    return value[(Ellipsis,) + box.slices]


def at_edge(value, box, cell, fill):
    """The per-pole values of one edge or a range of edges; ``fill`` where no pole can reach."""
    cell = tuple(cell)
    if box is None:
        return value[(slice(None),) + cell]
    if any(isinstance(i, slice) for i in cell):
        cut = tuple(i if isinstance(i, slice) else slice(int(i), int(i) + 1) for i in cell)
        rows = tuple(slice(None) if isinstance(i, slice) else 0 for i in cell)
        return BoxOperand(value, box, fill)[(slice(None),) + cut][(slice(None),) + rows]
    if any(not lo <= int(i) < hi for i, (lo, hi) in zip(cell, box.bounds)):
        return jnp.full(value.shape[:1], fill, value.dtype)
    return value[(slice(None),) + tuple(int(i) - lo for i, (lo, _) in zip(cell, box.bounds))]


class BoxOperand:
    """A box array that is cut like the whole-grid array it stands for, ``fill`` outside the box."""

    def __init__(self, value, box, fill):
        self.value, self.box, self.fill = value, box, fill
        self.shape = (*value.shape[:-3], *box.domain_shape)
        self.ndim = value.ndim

    def __getitem__(self, cut):
        inner, pad = [], []
        for part, n, (lo, hi) in zip(cut[-3:], self.box.domain_shape, self.box.bounds):
            start, stop, _ = part.indices(n)
            stop = max(start, stop)
            first = min(max(start, lo), stop)
            last = max(min(stop, hi), first)
            inner.append(slice(max(first - lo, 0), max(last - lo, 0)))
            pad.append((first - start, stop - last))
        value = self.value[(*cut[:-3], *inner)]
        return _pad(value, (*((0, 0),) * (value.ndim - 3), *pad), self.fill)


class BoxWindow:
    """The cells a box's edge averages read: the box and one row before it on each axis.

    The wall row and the row before the first one are resolved here, by the
    material's own outside rule, so the window itself has no wall or seam.
    """

    def __init__(self, box, periodic, high_wall):
        self.box, self.rows = box, []
        for (lo, hi), n, wraps, wall in zip(box.bounds, box.domain_shape, periodic, high_wall):
            rows = np.arange(lo - 1, hi)
            if lo == 0:
                rows[0] = n - 1 if wraps else 0
            if n > 1 and not wraps and wall is not False:
                xp = np if isinstance(wall, (bool, np.bool_)) else jnp
                rows = xp.where(wall & (rows == n - 1), n - 2, rows)
            self.rows.append(rows)
        self.shape = tuple(len(rows) for rows in self.rows)

    @staticmethod
    def _take(value, rows, axis):
        xp = np if isinstance(value, np.ndarray) and isinstance(rows, np.ndarray) else jnp
        return xp.take(value, rows, axis=axis)

    def cells(self, value):
        if value is None:
            return None
        for axis, rows in enumerate(self.rows):
            value = self._take(value, rows, axis)
        return value

    def widths(self, sizes):
        return None if sizes is None else tuple(
            None if d is None else self._take(d, rows, 0) for d, rows in zip(sizes, self.rows))

    def wire_factors(self, factors):
        """The box's edge factors, with ones on the row that only fed the averages."""
        return replace(factors, electric=tuple(None if f is None else _pad(
            on_box(f, self.box), ((1, 0),) * 3, 1) for f in factors.electric))

    @staticmethod
    def edges(tree):
        """Drop the rows that only fed the averages."""
        return jax.tree.map(lambda a: a[..., 1:, 1:, 1:], tree)


def mask_support(shape, masks, periodic=(False,) * 3, *, high_wall, weights=None):
    """Bound the final edge weights, including wall and seam transfers."""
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
                        indices |= np.asarray(eager_setup(lambda xp, w: w.any(axis=tuple(i for i in range(3) if i != axis)), w))
            return _bounds(reach, shape)
    box = masks.box if isinstance(masks, PoleMasks) else _incident_box(shape, masks, periodic, high_wall)
    return box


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


class ComponentDispersion(NamedTuple):
    """ADE pole coefficients; weights exist only for dt-less direct callers."""

    poles: tuple
    coefficients: Any
    weights: object
    dt: object
    box: object = None

    def stored_shape(self, shape):
        """Grid shape of the coefficients and weights."""
        box = coefficient_box(self.box)
        return shape if box is None else box.shape

    def on_edges(self):
        """The coefficients of every edge of the grid, one array per component; a pole of strength 0 off the box."""
        box = coefficient_box(self.box)
        *rates, strength = (value if isinstance(value, tuple) else (value,) * 3 for value in self.coefficients)
        if box is None:
            return *rates, strength
        fills = (1.,) * len(rates) + (0.,)
        concrete = not any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(self.coefficients))
        with jax.ensure_compile_time_eval() if concrete else nullcontext():
            return tuple(tuple(on_grid(a, box, box.domain_shape, fill) for a in value)
                         for value, fill in zip((*rates, strength), fills))

    def at(self, cell):
        """The coefficients of one edge, one value per pole."""
        box = coefficient_box(self.box)
        fills: tuple = (1., (0.,) * 3) if len(self.coefficients) == 2 else (1., 1., 0.)
        return tuple(jax.tree.map(lambda a, fill=fill if not isinstance(fill, tuple) else fill[0]:
                                  at_edge(a, box, cell, fill), value)
                     for value, fill in zip(self.coefficients, fills))


def _once_per_mask(build, masks):
    """Poles of one material share its mask array, and so one result."""
    built = {id(m): None for m in masks}
    for m in masks:
        if built[id(m)] is None:
            built[id(m)] = build(m)
    return [built[id(m)] for m in masks]


def _realize_poles(spec, periodic, kind, grid, shape, *, high_wall, cell_sizes=None, view=None, field_dtype, box=None,
                   wire_factors=None):
    """Pole terms on the box their edge averages can reach, or on the whole grid without one."""
    if spec is None:
        return None
    from rfx.materials.pole_map import sample_spec, is_map, build_map_coeffs, window_map
    if kind == "Lorentz":
        spec = sample_spec(spec, grid, shape)
    poles, masks = spec
    if isinstance(masks, (tuple, list)):
        if len(masks) != len(poles):
            raise ValueError(f"Expected {len(poles)} {kind} masks, got {len(masks)}")
    else:
        masks = [masks] * len(poles)
    from rfx.model.materials import _view_wall_cells, pole_component_weights
    if box is None and view is None:
        box = mask_support(shape, masks, periodic, high_wall=high_wall)
    declared, edges, window = tuple(poles), None, None
    if coefficient_box(box) is not None:
        window = BoxWindow(box, periodic, high_wall)
        masks = _once_per_mask(lambda m: window.cells(_view_wall_cells(m, grid, view, high_wall)), masks)
        poles = [window_map(p, window) for p in poles]
        cell_sizes, shape, edges = window.widths(cell_sizes), window.shape, window.edges
        periodic = high_wall = (False,) * 3
        view = None
    weights = tuple(_once_per_mask(lambda m: pole_component_weights(
        _view_wall_cells(m, grid, view, high_wall), periodic, high_wall=high_wall,
        cell_sizes=cell_sizes, field_dtype=field_dtype), masks))
    if wire_factors is not None:
        from rfx.model.thin_wire import scale_electric
        if window is not None:
            wire_factors = window.wire_factors(wire_factors)
        if grid is None or not any(is_map(p) for p in poles):
            weights = tuple(scale_electric(w if w is not None else (jnp.ones(shape),) * 3, wire_factors)
                            for w in weights)
    if grid is None:
        return ComponentDispersion(declared, None, weights if edges is None else edges(weights), None, box)
    if any(is_map(p) for p in poles):
        terms = build_map_coeffs(poles, masks, grid.dt, shape, weights, periodic=periodic,
                                 high_wall=high_wall, cell_sizes=cell_sizes)
        if wire_factors is not None:
            terms = (*terms[:-1], scale_electric(terms[-1], wire_factors))
        return ComponentDispersion(declared, terms if edges is None else edges(terms), None, grid.dt, box)
    if kind == "Debye":
        from rfx.materials.debye import debye_pole_coeffs as build
    else:
        from rfx.materials.lorentz import lorentz_pole_coeffs as build
    terms = build(poles, grid.dt, shape, weights)
    return ComponentDispersion(declared, terms if edges is None else edges(terms), None, grid.dt, box)
