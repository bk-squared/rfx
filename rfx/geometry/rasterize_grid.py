"""Unified geometry rasterization for all grid types.

Extracts the material-assembly loop from api.py / nonuniform.py /
subgridded.py into a single function that accepts any grid type
via a coordinate-provider abstraction.
"""

from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning, RfxRefusal

import warnings
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from rfx._traced_inputs import declared_as_pec
from rfx.core.jax_utils import is_tracer, traced_or_nonzero
from rfx._traced_refusal import TracedStructureRefusal
from rfx._internal._grid_metric import node_tie_tol
from rfx._internal._periodic import drawn_tol
from rfx.core.yee import MaterialArrays
from rfx.geometry.cell_table.nodes import _axis_node_positions, _uniform_axis_nodes
from rfx.geometry.csg import Box, Cylinder, Sphere, declared_bounds
from rfx.geometry.coverage import (
    cell_sampler,
    box_axis_volume as _box_axis_volume, cell_volume_coverage, sheet_edge_coverage,
)
from rfx.geometry._pole_keying import (
    _clear_pole_masks,
    _spec_from_pole_masks,
    accumulate_poles,
)


class GridCoords(NamedTuple):
    """Physical sample coordinates for rasterization.

    **Two conventions live behind this type, deliberately.**
    ``coords_from_uniform_grid`` and ``coords_from_nonuniform_grid`` return
    E-NODE positions (cell edges) — the samples the Yee stencil differences and
    that PEC/geometry act on. ``coords_from_fine_grid`` genuinely returns cell
    CENTRES for the subgrid fine region (subgrid-fenced, unchanged).

    Consumers must derive the centre FROM the node (``centre = node + d/2``). Subtracting ``d/2`` from node coordinates
    silently displaces every smoothed voxel by half a cell. Any producer must state which coordinate convention it
    returns.

    **Dtype contract**: concrete producers return HOST float64
    numpy arrays — exact node positions, independent of ``jax_enable_x64``.
    Do not ``jnp.asarray`` them before a comparison; under x64=0 that
    silently downcasts to float32, which flips inclusion at node-aligned
    faces (the defect). Only the traced NU producer (mesh as design
    variable) returns a float32 jnp array.
    """
    x: jnp.ndarray
    y: jnp.ndarray
    z: jnp.ndarray
    shape: tuple[int, int, int]


class ExactNodeSpineMissingWarning(AccuracyWarning):
    """A concrete NonUniformGrid axis has no float64 cell-size spine.

    ``coords_from_nonuniform_grid`` then widens the solver's float32 store
    to build node positions — values ~1e-10 m off the exact
    node line, which flips half-open inclusion at node-aligned faces (a
    node-aligned Box on a graded 0.3048 mm profile realized 2000 cells from
    the widened store against 1800 from the exact spine). ``make_nonuniform_grid`` always populates the spine on
    concrete profiles, so this fires only for grids assembled by hand or
    whose spine fields were replaced by non-float64 arrays.
    """


def coords_from_uniform_grid(grid) -> GridCoords:
    """Extract E-NODE coordinates from a uniform Grid.

    ``(arange - pad) * dx`` — node i at i*dx from the first interior node,
    despite the historical "cell-center" wording this docstring carried.
    Returns HOST float64 numpy arrays (see ``_uniform_axis_nodes``); do not
    ``jnp.asarray`` them before a comparison — under x64=0 that silently
    downcasts to float32, which is the defect.
    """
    nx, ny, nz = grid.shape
    dx = grid.dx
    pad_x, pad_y, pad_z = grid.axis_pads
    return GridCoords(x=_uniform_axis_nodes(nx, pad_x, dx),
                      y=_uniform_axis_nodes(ny, pad_y, dx),
                      z=_uniform_axis_nodes(nz, pad_z, dx),
                      shape=(nx, ny, nz))


def coords_from_nonuniform_grid(grid) -> GridCoords:
    """Extract E-NODE coordinates from a NonUniformGrid.

    All three axes use the per-cell spacing arrays (``dx_arr``,
    ``dy_arr``, ``dz``). The first interior cell on each axis is
    placed at physical position 0, matching the convention that a
    ``Box((0,0,0), (Lx,Ly,Lz))`` should tile the interior domain
    exactly.
    """





    pad_x_lo = int(getattr(grid, "pad_x_lo", grid.cpml_layers))
    pad_y_lo = int(getattr(grid, "pad_y_lo", grid.cpml_layers))
    pad_z_lo = int(getattr(grid, "pad_z_lo", grid.cpml_layers))
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    spine_missing = []

    def _axis_nodes(d_arr, pad_lo, d_exact, axis_name):




        if is_tracer(d_arr):
            d_j = jnp.asarray(d_arr)
            cum = jnp.concatenate([jnp.zeros((1,), dtype=d_j.dtype),
                                   jnp.cumsum(d_j)])
            nodes = cum[:-1] - cum[pad_lo]
            return nodes.astype(jnp.promote_types(d_j.dtype, jnp.float32))










        if d_exact is None or np.asarray(d_exact).dtype != np.float64:
            spine_missing.append(axis_name)
            d_np = np.asarray(d_arr)
        else:
            d_np = np.asarray(d_exact)
        return _axis_node_positions(d_np, pad_lo)

    x = _axis_nodes(grid.dx_arr, pad_x_lo, getattr(grid, "dx_arr_f64", None),
                    "x")
    y = _axis_nodes(grid.dy_arr, pad_y_lo, getattr(grid, "dy_arr_f64", None),
                    "y")
    z = _axis_nodes(grid.dz, pad_z_lo, getattr(grid, "dz_f64", None), "z")
    if spine_missing:
        warnings.warn(
            "NonUniformGrid carries no exact float64 cell-size spine on axis "
            f"{', '.join(spine_missing)} (dx_arr_f64 / dy_arr_f64 / dz_f64 "
            "is None or not float64): node positions were widened from the "
            "float32 store and can sit ~1e-10 m off the exact node line, "
            "which flips half-open inclusion at node-aligned faces"
            ". Build the grid with make_nonuniform_grid, or set the "
            "spine fields from the float64 profile.",
            ExactNodeSpineMissingWarning, stacklevel=user_stacklevel())

    return GridCoords(x=x, y=y, z=z, shape=(nx, ny, nz))


def coords_from_fine_grid(nx_f, ny_f, nz_f, dx_f, x_off, y_off, z_off) -> GridCoords:
    """Extract cell-center coordinates for a subgridded fine region.

    Uses cell centers (offset by dx_f/2), not cell edges. Host float64 like
    every other concrete producer — the fine region is
    cv12/13-fenced experimental, but its coordinates follow the same
    exactness rule so a face landing on a sample point is not decided by
    float32 rounding.
    """
    x = x_off + (np.arange(nx_f, dtype=np.float64) + 0.5) * float(dx_f)
    y = y_off + (np.arange(ny_f, dtype=np.float64) + 0.5) * float(dx_f)
    z = z_off + (np.arange(nz_f, dtype=np.float64) + 0.5) * float(dx_f)
    return GridCoords(x=x, y=y, z=z, shape=(nx_f, ny_f, nz_f))












def _uniform_axis_centres(n: int, pad: int, dx: float) -> np.ndarray:
    """Exact primal-cell CENTRES for a uniform axis: ``(i - pad + 1/2) * dx``.

    One float64 rounding, the same route a user takes when spelling a
    corner on a cell midpoint (``(m + 0.5) * dx``, the cv18 "midpoint
    recipe"), so a corner drawn there lands on the tie the contract
    documents (lo inclusive, hi exclusive).
    """
    return (np.arange(n, dtype=np.float64) - pad + 0.5) * float(dx)


def axis_cell_sizes(nodes) -> object:
    """Per-cell sizes from a node line: ``d[i] = x_{i+1} - x_i``; the last
    cell repeats the previous size (the last node opens a cell past the
    array).  Host float64 on concrete input, ``jnp`` on a tracer."""
    if is_tracer(nodes):
        d = jnp.diff(jnp.asarray(nodes))
        return jnp.concatenate([d, d[-1:]]) if d.size else jnp.ones((1,), dtype=jnp.asarray(nodes).dtype)
    x = np.asarray(nodes, dtype=np.float64)
    if x.size < 2:
        return np.ones((x.size,), dtype=np.float64)
    d = np.diff(x)
    return np.concatenate([d, d[-1:]])


def cell_sizes_from_uniform_grid(grid):
    dx = float(grid.dx)
    return tuple(np.full((n,), dx, dtype=np.float64) for n in grid.shape)


def footprint_sample_coords(grid, axes, carrier):
    """Sample a footprint at its carrier: nodes or forward cell centres.

    Unrequested axes retain their node samples. A ``GridCoords`` record is
    also accepted for node-carried sheets, preserving the caller's exact
    arrays (including coordinate-only and fine-grid callers).
    Non-periodic terminal nodes repeat the last width; periodic grids carry
    the seam cell's own width through ``grid.cells``.
    """
    if carrier not in ('node', 'cell'):
        raise ValueError(f'unknown footprint carrier {carrier!r}')
    coords = (grid if isinstance(grid, GridCoords) else
              coords_from_nonuniform_grid(grid) if hasattr(grid, 'dx_arr') else
              coords_from_uniform_grid(grid))
    samples = list(coords[:3])
    if carrier == 'node':
        return tuple(samples)
    for a in axes:
        nodes = samples[a]
        widths = grid.cells(a)
        xp = jnp if is_tracer(nodes) or is_tracer(widths) else np
        widths = xp.asarray(widths)
        if 'xyz'[a] not in getattr(grid, 'periodic_axes', '') and len(nodes) > 1:
            widths = xp.concatenate((widths[:len(nodes) - 1], widths[len(nodes) - 2:len(nodes) - 1]))
        samples[a] = nodes + widths / 2
    return tuple(samples)


def cell_sizes_from_nonuniform_grid(grid):
    """Per-cell sizes of a NonUniformGrid: the float64 spine when present
    (``dx_arr_f64`` / ``dy_arr_f64`` / ``dz_f64``), else the store."""
    out = []
    for store, exact in ((grid.dx_arr, getattr(grid, "dx_arr_f64", None)),
                         (grid.dy_arr, getattr(grid, "dy_arr_f64", None)),
                         (grid.dz, getattr(grid, "dz_f64", None))):
        if is_tracer(store):
            out.append(jnp.asarray(store))
        elif exact is not None and np.asarray(exact).dtype == np.float64:
            out.append(np.asarray(exact, dtype=np.float64))
        else:
            out.append(np.asarray(store, dtype=np.float64))
    return tuple(out)


def cell_centres_from_nodes(coords: GridCoords, cell_sizes=None) -> GridCoords:
    """Primal-cell centres ``node + d/2`` per axis (§1.1).

    ``cell_sizes`` is the per-cell size triple (from the grid's spine);
    when None it is derived from the node line.  A uniform-valued axis
    takes the closed form :func:`_uniform_axis_centres` so the uniform and
    non-uniform lanes cannot centre-sample a uniform axis differently.  Traced input keeps traced arithmetic.
    """
    axes = []
    for nodes, d in zip((coords.x, coords.y, coords.z),
                        cell_sizes if cell_sizes is not None else (None, None, None)):
        if d is None:
            d = axis_cell_sizes(nodes)
        if is_tracer(nodes) or is_tracer(d):
            nj = jnp.asarray(nodes)
            axes.append(nj + 0.5 * jnp.asarray(d, dtype=nj.dtype))
            continue
        x = np.asarray(nodes, dtype=np.float64)
        dd = np.asarray(d, dtype=np.float64)
        closed = None
        if x.size and dd.size and bool(np.all(dd == dd[0])):







            dx = float(dd[0])
            pad = int(round(-x[0] / dx)) if dx > 0 else 0
            if np.array_equal(x, _uniform_axis_nodes(x.size, pad, dx)):
                closed = _uniform_axis_centres(x.size, pad, dx)
        axes.append(closed if closed is not None else x + 0.5 * dd)
    return GridCoords(x=axes[0], y=axes[1], z=axes[2], shape=coords.shape)


def centres_from_uniform_grid(grid) -> GridCoords:
    nx, ny, nz = grid.shape
    pad_x, pad_y, pad_z = grid.axis_pads
    dx = grid.dx
    return GridCoords(x=_uniform_axis_centres(nx, pad_x, dx),
                      y=_uniform_axis_centres(ny, pad_y, dx),
                      z=_uniform_axis_centres(nz, pad_z, dx),
                      shape=(nx, ny, nz))


def centres_from_nonuniform_grid(grid, coords: GridCoords | None = None) -> GridCoords:
    if coords is None:
        coords = coords_from_nonuniform_grid(grid)
    return cell_centres_from_nodes(coords, cell_sizes_from_nonuniform_grid(grid))


def _material_cell_mask(shape, coords: GridCoords, centres: GridCoords, *,
                        grid=None, cell_sizes=None, domain_faces=None, name=None,
                        refuse_empty=True, size_rule=True):
    """Sample a material volume and refuse a declaration owning no cells.

    With ``refuse_empty`` and ``size_rule`` a Sphere or Cylinder too small to
    hold a primal-cell centre at every position is refused first, by its size
    (:mod:`rfx.geometry.curved_body_size`); the empty-mask test stays behind it.
    """
    if cell_sizes is None:
        cell_sizes = (cell_sizes_from_nonuniform_grid(grid) if hasattr(grid, 'dx_arr')
                      else cell_sizes_from_uniform_grid(grid) if grid is not None
                      else tuple(axis_cell_sizes(n) for n in coords[:3]))
    if isinstance(shape, Box):
        shape = _span_collapsed_axes(shape, centres, cell_sizes)
    mask = _sample_material_cells(shape, coords, centres, grid=grid,
                                 cell_sizes=cell_sizes, domain_faces=domain_faces)
    if refuse_empty:
        from rfx.geometry.curved import CurvedPatch
        from rfx.geometry.curved_body_size import refuse_small_body
        if size_rule:
            refuse_small_body(shape, centres, cell_sizes, name)
        empty = (True if isinstance(shape, CurvedPatch) else
                 _volume_is_empty(shape, centres, mask, cell_sizes,
                                  grid=grid, domain_faces=domain_faces))
        if empty:
            diagnostic_sizes, diagnostic_centres = cell_sizes, centres
            if grid is not None and any(is_tracer(v) for v in (*cell_sizes, *centres[:3])):
                nonuniform = hasattr(grid, 'dx_arr')
                diagnostic_sizes = (cell_sizes_from_nonuniform_grid(grid) if nonuniform
                                    else cell_sizes_from_uniform_grid(grid))
                diagnostic_centres = (centres_from_nonuniform_grid(grid) if nonuniform
                                      else centres_from_uniform_grid(grid))
            _refuse_zero_cells(shape, name, "Material volume",
                               cell_sizes=diagnostic_sizes, centres=diagnostic_centres)
        elif empty is None:



            corners: tuple[float, ...] = ()
            if isinstance(shape, (Box, Sphere, Cylinder)):
                lo, hi = shape.bounding_box()
                corners = (*lo, *hi)

            def check(value, *axes):
                if not np.any(value):
                    bounds = (axes[6:9], axes[9:12]) if corners else UNAVAILABLE
                    _refuse_zero_cells(shape, name, "Material volume", cell_sizes=axes[:3],
                                       centres=axes[3:6], bounds=bounds)
            from rfx._traced_check import traced_check
            traced_check("material volume", "nonempty cells", check,
                         mask, *cell_sizes, *centres[:3], *corners)
    return mask


def _span_collapsed_axes(box, centres, cell_sizes):
    """Span singleton sampling axes for standalone and three-dimensional callers.

    Realized two-dimensional volumes already span their invariant axis.
    """
    lo, hi = list(box.corner_lo), list(box.corner_hi)
    for a in range(3):
        c = centres[a]
        if len(c) == 1 and not is_tracer(c) and not is_tracer(cell_sizes[a]):
            half = float(np.asarray(cell_sizes[a])[0]) / 2
            lo[a] = min(float(lo[a]), float(np.asarray(c)[0]) - half)
            hi[a] = max(float(hi[a]), float(np.asarray(c)[0]) + half)
    return box if (lo, hi) == (list(box.corner_lo), list(box.corner_hi)) else Box(tuple(lo), tuple(hi))


def _sample_material_cells(shape, coords: GridCoords, centres: GridCoords, *,
                        grid=None, cell_sizes=None, domain_faces=None):
    """Sample material volumes on the primal-cell centres of their grid.

    Box leaves use the PEC volume window and its primal-width tie band.
    Node masks remain available for sheets, ports and geometry queries.
    Custom non-periodic uniform shapes may implement only mask(grid).
    """
    from rfx._internal._periodic import periodic_shape
    from rfx.geometry.curved import CurvedPatch
    from rfx.geometry.via import Via

    if isinstance(shape, CurvedPatch):


        return jnp.zeros(centres.shape, dtype=bool)
    if cell_sizes is None and (isinstance(shape, (Box, Via)) or cell_sampler(shape) is not None):
        cell_sizes = (cell_sizes_from_nonuniform_grid(grid) if hasattr(grid, 'dx_arr')
                      else cell_sizes_from_uniform_grid(grid) if grid is not None
                      else tuple(axis_cell_sizes(n) for n in coords[:3]))
    from rfx.model.realization_integrals import quantities
    sampling = quantities(grid, create=True) if grid is not None else {}
    rules = sampling.setdefault("material_sampling", {})
    declared_id = id(shape)
    if isinstance(shape, Box):
        _box_zero_axes(shape.corner_lo, shape.corner_hi)
        rules[declared_id] = "cell-centre material mask"
        return pec_volume_cell_mask(shape, centres, cell_sizes, grid=grid, domain_faces=domain_faces)
    if isinstance(shape, Via):
        result = jnp.zeros(centres.shape, dtype=bool)
        for box in shape._mask_components(cell_sizes[0][0]):
            result = result | _sample_material_cells(
                box, coords, centres, grid=grid, cell_sizes=cell_sizes, domain_faces=domain_faces)
        return result
    if grid is not None and not hasattr(shape, "mask_on_coords"):
        if getattr(grid, 'periodic_axes', ''):
            from rfx._internal._periodic import periodic_mask
            return periodic_mask(grid, shape, centres[:3])
        rules[declared_id] = "shape material mask"
        return shape.mask(grid)
    rules[declared_id] = "cell-centre material mask"
    return cell_volume_coverage(
        periodic_shape(grid, shape), grid, centres=centres, cell_sizes=cell_sizes,
        domain_faces=domain_faces)


def _local_cell(nodes, d, pos: float) -> float:
    """Size of the cell containing (or nearest to) physical position ``pos``."""
    x = np.asarray(nodes, dtype=np.float64)
    dd = np.asarray(d, dtype=np.float64)
    if x.size == 0:
        return 1.0
    k = int(np.clip(np.searchsorted(x, pos, side="right") - 1, 0, dd.size - 1))
    return float(dd[k])


def _nearest_plane(nodes, pos: float, d_local: float, *, what: str = "sheet",
                   name=None, axis: int = 0) -> int:
    """Node plane nearest ``pos``; an exact half-cell tie resolves LOWER
    (§1.3, today's ``n_vol == 1`` rule for a face-registered 1-cell Box).

    "Nearest" means within half a local cell.  A declaration further out
    than that is not on this node line at all — ``argmin`` would clamp it
    onto the end plane and the caller would get a conductor it never drew
    (the silently-relocated-metal class).  That raises.
    """
    x = np.asarray(nodes, dtype=np.float64)
    dist = np.abs(x - pos)
    k = int(np.argmin(dist))
    if dist[k] > 0.5 * d_local + node_tie_tol(pos, d_local):
        raise ValueError(
            f"{what} {name!r}: the declared plane {'xyz'[axis]} = {pos:.6g} m "
            f"lies {dist[k]:.6g} m from the nearest node line "
            f"({x[k]:.6g} m), more than half the local cell "
            f"({d_local:.6g} m) — it is outside this grid's node range "
            f"[{x[0]:.6g}, {x[-1]:.6g}] m, so it would be silently clamped "
            "onto an end plane. Move the declaration inside the domain or "
            "enlarge the domain.")


    from rfx._internal._grid_metric import nearest_node_index
    return nearest_node_index(x, pos, d_local)


def _drawn_extent(grid, axis):
    drawn = getattr(grid.domain, 'declared', grid.domain)
    return drawn[axis] if len(drawn) > axis and drawn[axis] > 0 else grid.domain[axis]


def volume_domain_faces(grid, coords=None):
    """Declared and realized high faces, excluding absorbing padding.

    The solved wall stands for the declared face while the two lie at most
    one cell apart. Farther apart, the declared face is a plane inside the
    model.
    """
    if getattr(grid, 'domain', None) is None:
        return None
    if coords is None:
        coords = (coords_from_nonuniform_grid(grid) if hasattr(grid, 'dx_arr')
                  else coords_from_uniform_grid(grid))
    faces: list = []
    for t, a in enumerate('xyz'):
        last = len(coords[t]) - getattr(grid, f'pad_{a}_hi', 0) - 1
        periodic = a in getattr(grid, 'periodic_axes', '')
        if last + 1 - getattr(grid, f'pad_{a}_lo', 0) <= (1 if periodic else 2):
            faces.append(None)
        elif periodic:
            faces.append((grid.domain[t], grid.domain[t]))
        else:
            wall, cell = coords[t][last], coords[t][last] - coords[t][last - 1]
            face = _drawn_extent(grid, t)
            xp = jnp if is_tracer(wall) else np
            near = wall - face <= cell + node_tie_tol(face, cell)
            faces.append((xp.where(near, face, wall), wall))
    return tuple(faces)


def drawn_high_faces(grid, declared=None):
    """The coordinate at which each solved high wall was drawn, per axis.

    A traced wall keeps the declared extent, which is concrete. ``declared``
    stands in for a grid that carries no domain.
    """
    faces = volume_domain_faces(grid)
    return declared if faces is None else tuple(
        grid.domain[t] if face is None else _drawn_extent(grid, t) if is_tracer(face[0]) else float(face[0])
        for t, face in enumerate(faces))


def _is_traced_coords(coords) -> bool:
    return any(is_tracer(c) for c in (coords.x, coords.y, coords.z))


def pec_volume_cell_mask(shape, centres: GridCoords, cell_sizes, *, grid=None, domain_faces=None):
    """Sample the primal cells of a PEC volume."""
    return cell_volume_coverage(
        shape, grid, centres=centres, cell_sizes=cell_sizes, domain_faces=domain_faces)


def _volume_is_empty(shape, centres: GridCoords, mask, cell_sizes, *, grid=None, domain_faces=None) -> bool | None:
    """Zero-cell test that never converts a jnp mask to bool (§1.5 refusal).

    Inside an outer ``jax.jit`` the grid coordinates are still concrete host
    arrays, but every jnp array built from them is a tracer, so a Python
    bool of ``jnp.any(mask)`` raises ``TracerBoolConversionError`` — the same class
    defect ``rfx/api/_compile.py`` documents and
    ``test_real_interior_pec_under_outer_jit_matches_eager`` covers.

    Decision order: a Box is decided on the HOST from its corners and the
    centre lines (exact, cheap); any other shape is decided from its mask
    only when that mask is concrete; a traced mask is undecidable here and
    returns ``None`` (the eager path already refused it, if it is empty).
    """
    lo = getattr(shape, "corner_lo", None)
    hi = getattr(shape, "corner_hi", None)
    axes = (centres.x, centres.y, centres.z)
    faces = domain_faces if domain_faces is not None else volume_domain_faces(grid)
    faces = faces if faces is not None else (None,) * 3
    if (lo is not None and hi is not None and not getattr(grid, 'periodic_axes', '')
            and not any(is_tracer(c) for c in (*axes, *cell_sizes))
            and not any(is_tracer(v) for face in faces if face is not None for v in face)):
        for i in range(3):
            if not np.any(_box_axis_volume(
                    axes[i], float(lo[i]), float(hi[i]), cell_sizes[i], faces[i])):
                return True
        return False
    if is_tracer(mask):
        return None
    return not bool(np.any(np.asarray(mask, dtype=bool)))


UNAVAILABLE = object()
"""``bounds`` value for a material volume whose bounds the caller cannot form."""


def _refuse_zero_cells(shape, name, what: str, *, cell_sizes=None, centres=None, bounds=None):
    """Refuse a declaration owning no cells.

    ``bounds`` = (corner_lo, corner_hi) from the caller, or :data:`UNAVAILABLE`;
    with None a material volume reads ``shape.bounding_box()``.
    """
    if what == "Material volume":
        if bounds is UNAVAILABLE:
            bounds = None
        elif bounds is None:
            bounds = shape.bounding_box() if hasattr(shape, 'bounding_box') else None
        thickness = (tuple(float(b - a) for a, b in zip(*bounds))
                     if bounds is not None else "unavailable")
        local: str | tuple[float, ...] = "unavailable"
        if (bounds is not None and cell_sizes is not None and centres is not None
                and not any(is_tracer(v) for v in (*cell_sizes, *centres[:3]))):
            local = tuple(float(np.asarray(d)[np.argmin(abs(np.asarray(c) - (a + b) / 2))])
                          for a, b, c, d in zip(*bounds, centres[:3], cell_sizes))
        raise RfxRefusal(
            f"{what} {name!r} ({type(shape).__name__}) rasterizes to ZERO cells: "
            f"drawn thickness (x, y, z) = {thickness} m; local cell widths at the layer midpoint "
            f"(x, y, z) = {local} m. Refine so a primal-cell centre lies inside "
            "the layer. There is no sub-cell dielectric film model; a conducting "
            "sheet uses add_thin_conductor (the sheet API).")
    raise RfxRefusal(
        f"{what} {name!r} ({type(shape).__name__}) rasterizes to ZERO cells "
        "on this grid: no primal-cell centre lies inside it, so it would "
        "silently vanish (the vaporized-metal class, now an error). A "
        "legacy radius=0 filament is a PolylineWire. A volume wire needs "
        "a radius of at least ~0.87 of the "
        "local cell (half the cell diagonal) to be sure of one centre — "
        "resolve the mesh or redraw the body.")


def sheet_spec_from_shape(shape, coords: GridCoords, cell_sizes=None, *,
                          normal_axis=None, name=None, lane: str = "",
                          refuse_thick: bool = False, grid=None, nominal_grid=None):
    """A :class:`SheetSpec` for a sheet declaration (§1.3).

    * plane = the node plane nearest the shape's mid-plane along
      ``normal_axis`` (default: the thinnest bounding-box axis); an exact
      half-cell tie resolves to the LOWER plane;
    * tangential edges follow the closed whole-edge coverage rule;
    * the sparse footprint retains their endpoint nodes;
    * ``refuse_thick`` (``add_thin_conductor``): a shape thicker than one
      local cell along its normal is not a sheet.

    On traced coordinates, a concrete normal resolves the sheet on the host
    nominal grid; its footprint then follows those nodes as the mesh moves.
    Traced in-plane axes require declared nominal profiles. A traced normal
    or traced coordinates without a nominal grid are refused.
    Returns the spec; raises ``ValueError`` on a zero footprint.
    """
    from rfx.boundaries.pec import SheetSpec, SheetFootprint
    from rfx.geometry.sheet_plane import _sheet_plane_setup

    setup = _sheet_plane_setup(
        shape, coords, cell_sizes, normal_axis=normal_axis, name=name, lane=lane,
        refuse_thick=refuse_thick, grid=grid, nominal_grid=nominal_grid)
    coords, cell_sizes, lo, hi, a, node_axes, _, plane, faces = setup
    shape_3 = (len(node_axes[0]), len(node_axes[1]), len(node_axes[2]))
    coverage = sheet_edge_coverage(
        shape, grid, normal_axis=a, plane=node_axes[a][plane], coords=node_axes,
        cell_sizes=cell_sizes, domain_faces=faces)
    fp = SheetFootprint(shape_3, a, plane, coverage.footprint)
    if not fp.any():
        raise ValueError(
            f"sheet {name!r}: the footprint rasterizes to ZERO nodes on this "
            f"grid{(' (' + lane + ' lane)') if lane else ''} at plane "
            f"{'xyz'[a]}={plane}; it would silently vanish. "
            "Widen the footprint to reach a node line or refine the mesh.")
    unwrapped = None
    if shape_3 != tuple(coords.shape):
        from rfx.boundaries.pec import _fold_sheet_nodes
        unwrapped = fp
        fp = _fold_sheet_nodes(fp, coords.shape, xp=np)
    return SheetSpec(normal_axis=a, plane=plane, footprint=fp,
                     name=name, unwrapped_footprint=unwrapped,
                     edge_u=coverage.edge_u, edge_v=coverage.edge_v,
                     join_by_bounds=isinstance(shape, Box),
                     drawn=_sheet_drawn_bounds(lo, hi, a, cell_sizes, grid=grid))


def refuse_vaporized_sheets(sheets, *, lane: str = "",
                            periodic=(False, False, False)):
    """Refuse a sheet PLANE that realizes no PEC edge.

    §1.3 unions every footprint on one ``(normal_axis, plane)`` BEFORE the
    edge rule, so the unit that must carry current is the plane, not the
    declaration: a patterned ground drawn as twenty half-cell boxes has
    single-node rows that realize nothing alone and one connected plane
    together. What cannot stand is a plane whose whole union realizes ZERO
    edges — metal that reaches node lines but never two adjacent ones, and
    so carries no current, the same silent vanishing a sub-cell Box is
    refused for on the volume side.

    Asked of the single owner (:func:`realized_pec_edge_masks`) rather than
    re-derived, so it cannot disagree with the solve — INCLUDING the run's
    ``periodic`` flags: a footprint whose only two occupied nodes sit either
    side of a periodic seam realizes one edge THROUGH the seam, and asking
    with the default non-periodic padding refused a conductor the solve
    realizes (measured on an x-periodic (7,7,7) grid with nodes (0,3,3) and
    (6,3,3): 1 Ex edge with ``(True, False, False)``, 0 with the default).
    """
    sheets = list(sheets or ())
    if not sheets:
        return
    from rfx.boundaries.pec import realized_pec_edge_masks as _rpem
    by_plane: dict = {}
    for sp in sheets:
        by_plane.setdefault((int(sp.normal_axis), int(sp.plane)), []).append(sp)
    for (axis, plane), group in by_plane.items():
        if any(is_tracer(sp.footprint) for sp in group):
            continue


        with jax.ensure_compile_time_eval():
            masks = _rpem(None, sheets=tuple(group), periodic=periodic)
        if any(is_tracer(m) for m in masks):
            continue
        if any(bool(np.asarray(m).any()) for m in masks):
            continue
        names = ", ".join(repr(getattr(sp, "name", None)) for sp in group)
        raise RfxRefusal(
            f"PEC sheet plane {'xyz'[axis]}={plane} realizes ZERO PEC edges on "
            f"this grid{(' (' + lane + ' lane)') if lane else ''}: its whole "
            f"footprint ({len(group)} declaration(s): {names}) reaches node "
            "line(s) but never two ADJACENT ones, so the metal carries no "
            "current and would silently vanish (the volume side "
            "refuses the same drawing). Widen the footprint to span "
            "at least one cell in an in-plane direction, or refine the mesh.")


def _sheet_drawn_bounds(lo, hi, normal, cell_sizes, *, grid=None, xp=np):
    """Retain bounds, tolerance, and concrete index-wrap length on every axis.

    Summing the stored cells spans one complete index cycle, including pad
    and any closing wall node. Uniform axes therefore wrap at shape[t]*dx;
    on declared periodic grids this is exactly the physical domain length.
    Traced periodic joins also need the physical length of the period.
    """
    import math
    if xp is np:
        lo, hi = tuple(min(a, b) for a, b in zip(lo, hi)), tuple(max(a, b) for a, b in zip(lo, hi))
    def bounds(t):
        if t == normal:
            return None
        width = float(np.min(cell_sizes[t])) if xp is np else jnp.min(jnp.asarray(cell_sizes[t]))
        entry = (lo[t], hi[t], 1e-6 * width)
        if 'xyz'[t] in getattr(grid, 'periodic_axes', ''):
            period = float(grid.domain[t])
            return (lo[t], hi[t], drawn_tol(period), period)
        return (*entry, math.fsum(cell_sizes[t])) if xp is np else entry

    return tuple(bounds(t) for t in range(3))


def sheet_footprint_traced(shape, coords: GridCoords, normal_axis: int, cell_sizes=None, *,
                           with_drawn=False, with_edges=False, grid=None):
    """Evaluate the same edge coverage on a differentiating mesh."""
    from rfx._internal._grid_metric import nearest_node_index
    from rfx.geometry.csg import OrientedBox
    from rfx.materials.thin_conductor import sheet_bounds

    if isinstance(shape, OrientedBox):
        raise NotImplementedError(
            "OrientedBox is a volume; axis-aligned sheet conversion is not implemented")

    lo, hi = sheet_bounds(shape)
    sizes = cell_sizes if cell_sizes is not None else tuple(
        jnp.diff(c) if len(c) > 1 else jnp.ones(1) for c in coords[:3])
    drawn = None if lo is None else _sheet_drawn_bounds(
        lo, hi, normal_axis, sizes, grid=grid, xp=jnp)
    a = int(normal_axis)
    nodes = jnp.asarray(coords[a])
    mid = 0.5 * (lo[a] + hi[a])
    if 'xyz'[a] in getattr(grid, 'periodic_axes', '') and not (is_tracer(mid) or is_tracer(coords[a])):
        from rfx._internal._periodic import plane_coordinate
        mid = plane_coordinate(grid, a, mid)
    k = jnp.clip(jnp.searchsorted(nodes, mid, side="right") - 1,
                 0, max(nodes.size - 2, 0))
    width = nodes[k + 1] - nodes[k] if nodes.size > 1 else 1.0
    plane = nearest_node_index(nodes, mid, width, xp=jnp)
    axes = list(coords[:3])
    for t in range(3):
        if t != a and 'xyz'[t] in getattr(grid, 'periodic_axes', ''):
            axes[t] = jnp.append(axes[t], grid.domain[t])
    coverage = sheet_edge_coverage(
        shape, grid, normal_axis=a, plane=nodes[plane],
        coords=axes, cell_sizes=sizes)
    def require_occupied(occupied):
        """Refuse an empty sheet even when its carrier coordinates are traced."""
        if not bool(occupied):
            raise ValueError("sheet footprint rasterizes to ZERO nodes; no covered edges")

    occupied = jnp.any(coverage.footprint)
    from rfx._traced_check import traced_check
    traced_check("conductor sheet", "nonempty footprint", require_occupied, occupied)
    view = [1, 1, 1]
    view[a] = len(nodes)
    mask = (jnp.expand_dims(coverage.footprint, a)
            & (jnp.arange(len(nodes)) == plane).reshape(view))
    unwrapped = None
    if mask.shape != tuple(coords.shape):
        from rfx.boundaries.pec import _fold_sheet_nodes
        unwrapped = mask
        mask = _fold_sheet_nodes(mask, coords.shape)
    if with_edges:
        return mask, drawn, coverage.edge_u, coverage.edge_v, unwrapped
    return (mask, drawn) if with_drawn else mask


class TracedShapeDimensionError(TracedStructureRefusal, jax.errors.ConcretizationTypeError):
    """Named traced-dimension refusal that callers catching JAX's error still see."""

    def __init__(self, message):
        TracedStructureRefusal.__init__(self, message)


def refuse_traced_conformal_shape(shape):
    """Keep traced PEC geometry out of host conformal table formation."""
    from rfx.geometry.smoothing import _shape_parameters
    declared = getattr(shape, "declared", shape)
    if any(is_tracer(value) for value in _shape_parameters(declared)):
        raise TracedShapeDimensionError(
            f"conformal PEC {type(declared).__name__} has traced shape parameters; "
            "use concrete geometry outside jit/vmap.")


def _box_zero_axes(lo, hi):
    if any(is_tracer(v) for corner in (lo, hi) for v in corner):
        raise TracedShapeDimensionError(
            "A Box with a traced extent cannot resolve its bounds on grid "
            "cells, for any material. Use concrete Box corners outside jit/vmap.")
    return [i for i in range(3) if float(hi[i]) - float(lo[i]) == 0.0]


def _subcell_axes(lo, hi, node_axes, cell_sizes):
    """Axes where the drawn extent is ``0 < extent < one local cell`` (§1.5).

    One spelling for every shape: the test is on the DRAWN extent (the
    shape's axis-aligned bounding box), never on what the raster happened
    to produce — "nothing is inferred from raster thickness or drawing
    direction".  A zero extent is not sub-cell: on a Box it is the sheet
    declaration, and on any other shape it falls through to the zero-cell
    refusal.
    """
    out = []
    for i in range(3):
        ext = float(hi[i]) - float(lo[i])
        if ext <= 0.0:
            continue
        mid = 0.5 * (float(lo[i]) + float(hi[i]))
        d_local = _local_cell(node_axes[i], cell_sizes[i], mid)
        if ext < (d_local - node_tie_tol(lo[i], d_local)
                  - node_tie_tol(hi[i], d_local)):
            out.append((i, ext, d_local))
    return out


def _refuse_subcell(subcell, shape, name, part=None):
    where = "; ".join(
        f"{'xyz'[i]} ({ext:.6g} m against a local cell of {d:.6g} m)"
        for i, ext, d in subcell)
    kind = type(shape).__name__
    if part == "barrel":
        raise RfxRefusal(
            f"The barrel of PEC Via {name!r} is thinner than one cell along {where}. The barrel is a "
            "volume, so give it at least one cell with a finer local mesh, or draw the via as a "
            "PolylineWire with radius=0 and its pads as zero-thickness Box sheets.")
    raise RfxRefusal(
        f"PEC {kind} {name!r} is thinner than one cell along {where}: "
        f"a {kind} passed to sim.add() is a VOLUME; declare a sheet (a "
        "zero-thickness Box or add_thin_conductor) or resolve the "
        "thickness. Nothing is inferred from raster thickness or drawing "
        "direction (lattice ownership contract, docs/public/model/conductors.mdx).")


def interior_lattice_mask(mask, grid, *, cell_axes=(False, False, False)):
    """Copy occupancy inside the realized domain for drawn-versus-solved reports.

    Node axes include both face nodes; cell axes stop before the high face
    node. Absorber continuation is excluded without changing array indices.
    """
    from rfx.boundaries.pec import SheetFootprint
    shape = mask.shape if isinstance(mask, SheetFootprint) else np.shape(mask)
    interior = tuple(slice(
        int(getattr(grid, f"pad_{a}_lo")),
        shape[i] - int(getattr(grid, f"pad_{a}_hi"))
        - int(cell_axes[i] and shape[i] > 1
              and a not in getattr(grid, 'periodic_axes', '')))
        for i, a in enumerate("xyz"))
    if isinstance(mask, SheetFootprint):
        a = mask.normal_axis
        out = np.zeros_like(mask.mask)
        if mask.plane in range(*interior[a].indices(shape[a])):
            sel = tuple(interior[t] for t in range(3) if t != a)
            out[sel] = mask.mask[sel]
        return SheetFootprint(mask.shape, a, mask.plane, out)
    arr = np.asarray(mask, dtype=bool)
    out = np.zeros_like(arr)
    out[interior] = arr[interior]
    return out


def interior_sheet_spec(spec, grid):
    """Restrict sheet edges and endpoint metadata to the declared domain."""
    from dataclasses import replace

    if not any(getattr(grid, f"pad_{a}_{side}") for a in "xyz" for side in ("lo", "hi")):
        return spec
    footprint = interior_lattice_mask(spec.footprint, grid)
    if spec.edge_u is None or spec.edge_v is None:
        return replace(spec, footprint=footprint)
    a = spec.normal_axis
    u, v = (t for t in range(3) if t != a)
    edges = []
    for data in (spec.edge_u, spec.edge_v):
        kept = np.zeros_like(data)
        interior = tuple(slice(getattr(grid, f"pad_{'xyz'[t]}_lo"),
                               n - getattr(grid, f"pad_{'xyz'[t]}_hi"))
                         for t, n in zip((u, v), data.shape))
        if getattr(grid, f"pad_{'xyz'[a]}_lo") <= spec.plane < (
                grid.shape[a] - getattr(grid, f"pad_{'xyz'[a]}_hi")):
            kept[interior] = data[interior]
        edges.append(kept)
    return replace(spec, footprint=footprint, edge_u=edges[0], edge_v=edges[1])


def wire_vertex_nodes(points, node_axes, cell_sizes, *, grid=None):
    """Node of each PolylineWire vertex, and the smallest cell at them.

    Each coordinate uses the shared lower-node tie band. The preflight
    co-location check reads this same function.
    """
    from rfx._internal._grid_metric import nearest_node_index
    nodes = []
    d_min = None
    for p in points:
        idx = []
        for t in range(3):
            x = np.asarray(node_axes[t], dtype=np.float64)
            if 'xyz'[t] in getattr(grid, 'periodic_axes', ''):
                from rfx._internal._periodic import interval_coordinates
                interval_coordinates(grid, t, p[t], p[t])
                x = np.append(x, float(grid.domain[t]))
            k = nearest_node_index(x, p[t], _local_cell(x, cell_sizes[t], p[t]))
            idx.append(k)
            d_here = float(np.asarray(cell_sizes[t], dtype=np.float64)[min(k, len(cell_sizes[t]) - 1)])
            d_min = d_here if d_min is None else min(d_min, d_here)
        nodes.append(tuple(idx))
    return nodes, d_min


def wire_filament_nodes(points, radius, node_axes, cell_sizes, *, grid=None):
    """Classify by the smaller transverse dual width at each segment that spans an edge.

    A segment snapped to one node counts only where every segment is, see ``_legs_on_one_node`` for the others.
    """
    if is_tracer(radius):
        raise NotImplementedError("PEC PolylineWire: a traced radius is not supported")
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("PEC PolylineWire radius must be finite and nonnegative")
    if radius >= .5 * max(float(np.max(np.asarray(d))) for d in cell_sizes):
        return None
    nodes, d_min = wire_vertex_nodes(points, node_axes, cell_sizes, grid=grid)
    if radius == 0:
        return nodes
    from rfx.model.thin_wire import transverse_widths
    from rfx.model.wire_end import lattice_radius
    periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
    limits, radii = [], []
    for p, q in zip(nodes, nodes[1:]):
        axes = [a for a in range(3) if p[a] != q[a]]
        if not axes:
            continue
        if len(axes) != 1:
            return None if radius >= .5 * d_min else nodes
        widths = transverse_widths(p, axes[0], cell_sizes, periodic, tuple(map(len, node_axes)))
        u, v = (sum(pair) / 2 for pair in widths.values())
        limits.append(min(u, v))
        radii.append(lattice_radius(u, v))
    if not radii:
        return None if radius >= .5 * d_min else nodes
    if radius >= .5 * min(limits):
        if radius < .5 * max(limits):
            raise RfxRefusal(
                f"PEC PolylineWire radius {radius:g} m is at least half a cell across one leg and less across "
                f"another (smaller transverse cells {min(limits):g} to {max(limits):g} m). Draw such legs as "
                "separate wires, or use transverse cells of one size.")
        return None
    if float(radius) < np.nextafter(.005 * max(limits), 0.):
        raise RfxRefusal("PEC PolylineWire radius is below 0.005 times the smaller transverse cell")
    largest = min(min(radii), .5 * min(limits))
    if float(radius) > np.nextafter(largest, np.inf):
        raise RfxRefusal(
            f"PEC PolylineWire radius {float(radius)} m exceeds the largest accepted thin-wire radius "
            f"on this mesh, {largest} m. A thin wire must be within the lattice filament radius "
            "and below half the smaller mean transverse width. Use transverse cells at least about "
            "5.04 radii wide, or refine until the radius is at least half a cell on every leg "
            "to draw the wire as a volume.")
    return nodes


def _legs_on_one_node(shape, radius, nodes, cell_sizes, cell_mask):
    """The path of a thin wire without the legs that snap to one node, and the cells of these legs.

    Such a leg is what it is when drawn alone: a volume from half the smallest cell at its node. A smaller radius
    leaves its vertices in the path, which refuses them.
    """
    from dataclasses import replace
    path, cells, radius = [nodes[0]], None, float(radius)
    for p, q, node, after in zip(shape.points, shape.points[1:], nodes, nodes[1:]):
        if node == after and radius >= .5 * min(float(d[min(i, len(d) - 1)]) for d, i in zip(cell_sizes, node)):
            leg = cell_mask(replace(shape, points=(p, q)))
            cells = leg if cells is None else cells | leg
        else:
            path.append(after)
    return path, cells


def _static_wire_min_cell(points, node_axes, cell_sizes):
    """Local radius cutoff from host metrics, without reading traced nodes.

    A constant static profile needs no vertex index. A graded profile needs
    its static node axis to locate the nearest nodes, just as
    ``wire_vertex_nodes`` does. Mesh-design profiles have no nominal host
    copy in ``make_nonuniform_grid``; never substitute a boundary spacing.
    """
    from rfx._internal._grid_metric import nearest_node_index
    if not any(map(is_tracer, (*node_axes, *cell_sizes))):
        nodes, minimum = wire_vertex_nodes(points, node_axes, cell_sizes)
        if all(node == nodes[0] for node in nodes):
            return minimum
    widths = []
    for t, (axis, sizes) in enumerate(zip(node_axes, cell_sizes)):
        if is_tracer(sizes):
            raise NotImplementedError(
                "PEC PolylineWire radius requires static lattice metrics: "
                f"{'xyz'[t]} cell sizes are traced and no nominal untraced "
                "profile is available to decide 0 < a < 0.5*d_min.")
        d = np.asarray(sizes, dtype=np.float64)
        if np.all(d == d[0]):
            widths.append(float(d[0]))
        else:
            if is_tracer(axis):
                raise NotImplementedError(
                    "PEC PolylineWire radius requires static lattice metrics: "
                    f"the graded {'xyz'[t]} profile has no static node axis "
                    "to locate the wire vertices and decide 0 < a < 0.5*d_min.")
            x = np.asarray(axis, dtype=np.float64)
            indices = [nearest_node_index(x, p[t], _local_cell(x, d, p[t])) for p in points]
            widths.append(min((d[max(0, i-1)] + d[min(i, len(d)-1)]) / 2 for i in indices))
    axes = {a for start, stop in zip(points, points[1:])
            for a in range(3) if start[a] != stop[a]}
    if len(axes) == 1:
        return min(w for a, w in enumerate(widths) if a not in axes)
    return min(widths)


def classify_pec_entry(shape, coords: GridCoords, centres: GridCoords,
                       cell_sizes=None, *, name=None, part=None, grid=None, domain_faces=None,
                       sub_region=False, nominal_grid=None):
    """Classify one PEC geometry entry (``sim.add(shape, material=pec)``).

    Returns ``(cell_mask, sheet, wire)``: a centre-sampled VOLUME cell mask, a :class:`SheetSpec` or a
    :class:`WireSpec` (§1.5 / §1.4). One of the three is set, except for a thin wire with legs on one node,
    which also returns the cells of those legs.  Refusals (all ``ValueError``):

    * Box with two or three zero-extent axes (a line / a point);
    * Box with ``0 < extent < one local cell`` along any axis — a Box is a
      volume; declare a sheet (a zero-thickness Box or add_thin_conductor)
      or resolve the thickness;
    * PEC PolylineWire with a positive subcell radius outside the thin-wire range;
    * a ``Via``, which ``Simulation.add`` splits into its pieces;
    * any shape whose centre-sampled volume is empty (concrete only).

    A traced wire radius or unavailable static local lattice metrics raises
    ``NotImplementedError``. With static metrics, resolved wires retain the
    centre-sampled volume path even when the coordinates are traced.
    """
    from rfx.boundaries.pec import WireSpec, wire_path_edge_masks
    from rfx._internal._periodic import periodic_shape
    from rfx.geometry.via import Via
    if isinstance(shape, Via):
        raise RfxRefusal(
            f"PEC Via {name!r} reached the mesh in one piece: its barrel is a volume and its "
            "pads are sheets. Add it with Simulation.add() after its metal is registered, or "
            "add the shapes of via.to_shapes() one by one.")
    pts = getattr(shape, "points", None)
    radius = getattr(shape, "radius", None)
    if isinstance(shape, Sphere) and is_tracer(radius):
        raise TracedShapeDimensionError(
            "A PEC Sphere with a traced radius cannot check its resolved "
            "volume. Use a concrete radius outside jit/vmap.")

    if pts is not None and is_tracer(radius):
        raise NotImplementedError(
            "PEC PolylineWire requires a static radius to choose "
            "filament or volume; a traced radius is not supported.")
    shape = periodic_shape(grid, shape)

    traced = _is_traced_coords(coords) or _is_traced_coords(centres)
    node_axes = (coords.x, coords.y, coords.z)
    if cell_sizes is None:
        cell_sizes = tuple(axis_cell_sizes(n) for n in node_axes)
    lo = getattr(shape, "corner_lo", None)
    hi = getattr(shape, "corner_hi", None)
    if lo is not None and hi is not None:
        zero = _box_zero_axes(lo, hi)
        if len(zero) >= 2:
            raise ValueError(
                f"PEC Box {name!r} has zero extent along "
                f"{'/'.join('xyz'[i] for i in zero)}: a line or a point is not "
                "a conductor. A filament is a PolylineWire; a sheet has exactly "
                "one zero-extent axis.")
        if len(zero) == 1:
            return None, sheet_spec_from_shape(
                shape, coords, cell_sizes, normal_axis=zero[0], name=name, grid=grid,
                nominal_grid=nominal_grid), None
        if not traced:
            subcell = _subcell_axes(lo, hi, node_axes, cell_sizes)
            if subcell:
                _refuse_subcell(subcell, shape, name, part)
        mask = pec_volume_cell_mask(shape, centres, cell_sizes, grid=grid, domain_faces=domain_faces)
        if (not traced and (not sub_region or _inside_cells(shape, centres, cell_sizes))
                and _volume_is_empty(shape, centres, mask, cell_sizes, grid=grid, domain_faces=domain_faces)):
            _refuse_zero_cells(shape, name, "PEC volume")
        return mask, None, None
    wire_traced, wire_sizes = traced, cell_sizes
    if pts is not None and radius is not None and not is_tracer(radius):
        radius = float(radius)
    if pts is not None and radius is not None and traced and radius > 0:
        if nominal_grid is not None and hasattr(nominal_grid, "is_traced"):
            from rfx.model.thin_wire import wire_widths
            wire_sizes = wire_widths(nominal_grid)
            if not any(is_tracer(w) for w in wire_sizes):
                node_axes = tuple(_axis_node_positions(w, getattr(nominal_grid, f"pad_{a}_lo"))
                                  for a, w in zip("xyz", wire_sizes))
                wire_traced = False
        if wire_traced and radius < .5 * _static_wire_min_cell(pts, node_axes, wire_sizes):
            raise NotImplementedError("PEC PolylineWire radius requires static nodes at the wire on a traced mesh")
    if pts is not None and radius is not None and not wire_traced:
        nodes = wire_filament_nodes(pts, radius, node_axes, wire_sizes, grid=grid)
        if nodes is not None:
            dots = None
            if radius:
                nodes, dots = _legs_on_one_node(shape, radius, nodes, wire_sizes, lambda leg: pec_volume_cell_mask(
                    leg, centres, cell_sizes, grid=grid, domain_faces=domain_faces))
            if radius and nominal_grid is not None and hasattr(nominal_grid, "is_traced"):
                from rfx.model.graded_admission import refuse_window_cells
                for t, axis in enumerate("xyz"):
                    if nominal_grid.is_traced(axis) and nominal_grid._axis_exact(axis) is None:
                        for start, stop in zip(nodes, nodes[1:]):
                            lo, hi = sorted((start[t], stop[t]))
                            indices = np.arange(lo - 1, hi + 1)
                            if axis in nominal_grid.periodic_axes:
                                indices %= coords.shape[t]
                            else:
                                indices = indices[(indices >= 0) & (indices < coords.shape[t]-1)]
                            refuse_window_cells(nominal_grid, axis, indices,
                                                "PEC PolylineWire radius requires static cell sizes at the wire")
            if getattr(grid, 'periodic_axes', ''):
                extended = tuple(n + int('xyz'[a] in grid.periodic_axes)
                                 for a, n in enumerate(coords.shape))
                from jax import ensure_compile_time_eval
                with ensure_compile_time_eval():
                    raw = wire_path_edge_masks(nodes, extended)
                folded_edges = []
                for mask in raw:
                    mask = np.asarray(mask).copy()
                    for a in range(3):
                        if 'xyz'[a] in grid.periodic_axes:
                            first_index: list[slice | int] = [slice(None)] * 3
                            last_index: list[slice | int] = [slice(None)] * 3
                            first_index[a], last_index[a] = 0, -1
                            mask[tuple(first_index)] |= mask[tuple(last_index)]
                            mask = np.take(mask, range(coords.shape[a]), axis=a)
                    with ensure_compile_time_eval():
                        folded_edges.append(jnp.asarray(mask))
                edges = tuple(folded_edges)
            else:
                with jax.ensure_compile_time_eval():
                    edges = wire_path_edge_masks(nodes, coords.shape)
            return dots, None, WireSpec(edges=edges, name=name, radius=float(radius))
    elif not traced:








        from rfx.materials.thin_conductor import sheet_bounds
        bb_lo, bb_hi = sheet_bounds(shape)
        if bb_lo is not None and bb_hi is not None:

            if any(is_tracer(value) for value in jax.tree_util.tree_leaves((bb_lo, bb_hi))):
                kind = type(shape).__name__
                fields = " and ".join(
                    field for field in ("radius", "height", "center")
                    if any(is_tracer(value) for value in
                           jax.tree_util.tree_leaves(getattr(shape, field, None)))
                ) or "dimension"
                raise TracedShapeDimensionError(
                    f"A PEC {kind} with a traced {fields} cannot check its resolved "
                    f"volume. Use a concrete {fields} outside jit/vmap.")
            subcell = _subcell_axes(bb_lo, bb_hi, node_axes, cell_sizes)
            if subcell:
                _refuse_subcell(subcell, shape, name, part)
    mask = pec_volume_cell_mask(shape, centres, cell_sizes, grid=grid, domain_faces=domain_faces)
    if not traced and _volume_is_empty(shape, centres, mask, cell_sizes, grid=grid, domain_faces=domain_faces):
        if pts is not None and radius is not None:
            raise RfxRefusal(
                f"PEC PolylineWire radius {float(radius):g} m draws a volume that rasterizes to ZERO cells. "
                "A thin wire must be within the lattice filament radius and strictly below half the smaller "
                "mean transverse width on every leg. Refine until the volume covers cell centres or use "
                "transverse cells at least about 5.04 radii wide.")
        _refuse_zero_cells(shape, name, "PEC volume")
    return mask, None, None


def _inside_cells(shape, centres, cell_sizes) -> bool:
    """Whether a shape is drawn wholly inside the cells sampled here. A refinement region
    holds only part of a body that crosses its boundary (or none of one outside it); the
    coarse grid holds that body and refuses it there if it owns no cell at all."""
    box = getattr(shape, "bounding_box", lambda: None)()
    if box is None or _is_traced_coords(centres):
        return True
    return all(float(lo) >= float(c[0] - w[0] / 2) and float(hi) <= float(c[-1] + w[-1] / 2)
               for lo, hi, c, w in zip(box[0], box[1], centres[:3], cell_sizes))


def rasterize_geometry(
    geometry_entries,
    material_resolver,
    coords: GridCoords,
    *,
    pec_sigma_threshold: float = 1e6,
    thin_conductors=None,
    thin_conductor_applier=None,
    grid=None,
    centres: GridCoords | None = None,
    cell_sizes=None,
    domain_faces=None,
    sheets: list | None = None,
    wires: list | None = None,
    periodic=(False, False, False),
    pole_geometry_entries=None,
    geometry_masks: list | None = None,
    assembly_entries: list | None = None,
    sub_region: bool = False,
):
    """Rasterize geometry entries onto material arrays.

    This is the single shared implementation used by all runner paths
    (uniform, non-uniform, subgridded).

    Parameters
    ----------
    geometry_entries : list of _GeometryEntry
        Each has .shape (Shape) and .material_name (str).
    pole_geometry_entries : list or None
        Original entries in the same order, before conductor continuation.
        When provided, dispersion masks retain this declared occupancy.
    material_resolver : callable(name) -> MaterialSpec
        Resolves material name to MaterialSpec.
    coords : GridCoords
        Sample coordinates from any grid type — E-NODES for the uniform and
        non-uniform builders, cell centres for the subgrid fine region (see
        ``GridCoords``). Material volumes use the supplied cell centres.
    pec_sigma_threshold : float
        Conductivity above which a material is treated as PEC.
    thin_conductors : list or None
        ThinConductor entries to apply after geometry.
    thin_conductor_applier : callable or None
        Function(grid, tc, materials, pec_mask, sheets) -> (materials, pec_mask).
    grid : Grid or NonUniformGrid or None
        Original grid object, needed by thin_conductor_applier.
    centres : GridCoords or None
        Primal-cell CENTRES for material and PEC volume sampling.  ``None``
        derives them from ``coords`` as ``node + d/2``; the subgrid fine
        lane, whose ``coords`` already are centres, passes them explicitly.
    cell_sizes : (dx, dy, dz) per-cell arrays or None
        The grid's per-cell sizes (spine); ``None`` derives them from the
        node line.
    sheets, wires : list or None
        Out-parameters: PEC sheets (:class:`SheetSpec`) and PEC filaments
        (:class:`WireSpec`) classified from the PEC entries are appended
        here.  They own no cell and are NOT in ``pec_mask``; a caller that
        passes no collector and has such an entry gets a ``ValueError``
        rather than a silently vanished conductor.

    Returns
    -------
    materials : MaterialArrays
    debye_spec : (poles, masks) or None
    lorentz_spec : (poles, masks) or None
    pec_mask : bool array or None
    pec_shapes : list of Shape
    kerr_chi3 : float array or None
    """
    from rfx.materials.debye import DebyePole
    from rfx.materials.lorentz import LorentzPole

    if domain_faces is None:
        domain_faces = volume_domain_faces(grid)
    shape = coords.shape
    eps_r = jnp.ones(shape, dtype=jnp.float32)
    sigma = jnp.zeros(shape, dtype=jnp.float32)
    mu_r = jnp.ones(shape, dtype=jnp.float32)
    chi3_arr = jnp.zeros(shape, dtype=jnp.float32)
    pec_mask = jnp.zeros(shape, dtype=jnp.bool_)
    pec_shapes: list = []
    has_pec_cells = False
    has_kerr = False
    if cell_sizes is None:
        cell_sizes = tuple(axis_cell_sizes(n) for n in (coords.x, coords.y, coords.z))
    if centres is None:
        centres = cell_centres_from_nodes(coords, cell_sizes)



    debye_masks_by_pole: dict[DebyePole | int, tuple[DebyePole, jnp.ndarray]] = {}
    lorentz_masks_by_pole: dict[LorentzPole | int, tuple[LorentzPole, jnp.ndarray]] = {}

    for entry_index, entry in enumerate(geometry_entries):
        mat = material_resolver(entry.material_name)
        metal = declared_as_pec(mat.sigma, pec_sigma_threshold, entry.material_name)
        refuse = not metal and (not sub_region or _inside_cells(entry.shape, centres, cell_sizes))
        mask = _material_cell_mask(entry.shape, coords, centres,
                                   grid=grid if getattr(grid, 'periodic_axes', '') else None,
                                   cell_sizes=cell_sizes, domain_faces=domain_faces,
                                   name=entry.material_name, refuse_empty=refuse)

        if metal:
            cells, sheet, wire = classify_pec_entry(
                entry.shape, coords, centres, cell_sizes,
                name=entry.material_name, part=getattr(entry, "part", None), grid=grid,
                domain_faces=domain_faces, sub_region=sub_region)
            if assembly_entries is not None:
                declared_entry = entry if pole_geometry_entries is None else pole_geometry_entries[entry_index]
                assembly_entries.append((id(declared_entry), cells, sheet, wire, entry.shape))
            if cells is not None:
                has_pec_cells = True
                pec_mask = pec_mask | cells
                mask = cells
            if sheet is not None:
                if sheets is None:
                    raise ValueError(
                        "PEC sheet declared, but this lane collects no sheets "
                        "(rasterize_geometry(sheets=None)); refusing to drop it silently.")
                sheets.append(sheet)
            if wire is not None:
                if wires is None:
                    raise ValueError(
                        "PEC PolylineWire filament declared, but this lane "
                        "collects no wires (rasterize_geometry(wires=None)); "
                        "refusing to drop it silently.")
                wires.append(wire)
            pec_shapes.append(entry.shape)
        else:
            eps_r = jnp.where(mask, mat.eps_r, eps_r)
            sigma = jnp.where(mask, mat.sigma, sigma)
            mu_r = jnp.where(mask, mat.mu_r, mu_r)




            if has_kerr:
                chi3_arr = jnp.where(mask, 0.0, chi3_arr)
            _clear_pole_masks(debye_masks_by_pole, mask)
            _clear_pole_masks(lorentz_masks_by_pole, mask)

        if geometry_masks is not None and not metal:
            declared_entry = (entry if pole_geometry_entries is None
                              else pole_geometry_entries[entry_index])
            geometry_masks.append((id(declared_entry), mask))

        if traced_or_nonzero(mat.chi3):
            chi3_arr = jnp.where(mask, mat.chi3, chi3_arr)
            has_kerr = True

        pole_mask = mask
        if pole_geometry_entries is not None and (mat.debye_poles or mat.lorentz_poles):
            declared = pole_geometry_entries[entry_index].shape
            pole_mask = _material_cell_mask(declared, coords, centres,
                                            grid=grid if getattr(grid, 'periodic_axes', '') else None,
                                            cell_sizes=cell_sizes, domain_faces=domain_faces,
                                            name=entry.material_name, refuse_empty=refuse)
            if metal and cells is not None:
                pole_mask = pec_volume_cell_mask(declared, centres, cell_sizes, grid=grid, domain_faces=domain_faces)

        accumulate_poles(debye_masks_by_pole, mat.debye_poles, pole_mask)
        accumulate_poles(lorentz_masks_by_pole, mat.lorentz_poles, pole_mask)

    materials = MaterialArrays(eps_r=eps_r, sigma=sigma, mu_r=mu_r)


    if thin_conductors and thin_conductor_applier and grid is not None:
        for tc in thin_conductors:
            materials, pec_mask = thin_conductor_applier(
                grid, tc, materials, pec_mask=pec_mask, sheets=sheets)
            if tc.is_pec:
                pec_shapes.append(tc.shape)

                has_pec_cells = True

    debye_spec = _spec_from_pole_masks(debye_masks_by_pole)
    lorentz_spec = _spec_from_pole_masks(lorentz_masks_by_pole)



    has_pec = has_pec_cells if is_tracer(pec_mask) else bool(jnp.any(pec_mask))
    kerr_chi3 = chi3_arr if has_kerr else None
    refuse_vaporized_sheets(sheets, lane="non-uniform", periodic=periodic)
    return materials, debye_spec, lorentz_spec, pec_mask if has_pec else None, pec_shapes, kerr_chi3


def periodic_flags_from_axes(periodic_axes) -> tuple[bool, bool, bool]:
    """``"xy"`` -> ``(True, True, False)``; ``None``/``""`` -> all False."""
    s = periodic_axes or ""
    return ("x" in s, "y" in s, "z" in s)


class PadFillShortfall(RfxRefusal):
    """A declared structure is not rasterized to a face whose pad is filled
    from it.

    ``ValueError`` and not ``RuntimeError``: the
    degrade guards that let an advisory path survive a bad build already catch
    ``(ValueError, TypeError, NotImplementedError, KeyError, AttributeError,
    IndexError)`` -- see ``rfx/preflight/realization.py`` -- and a new
    exception type outside that set turned a reportable finding into a hard
    failure of the report.
    """





_DOCUMENTED_HI_FACE_SHORTFALL = 1


def assert_declared_span_is_filled(name, shape, mask, grid, domain, *,
                                   shortfall_limit=_DOCUMENTED_HI_FACE_SHORTFALL,
                                   record=None):
    """Raise when a structure declared out to a padded face is not rasterized
    to within one node of it.

    The fallback in ``extend_cpml_pad_materials`` sources a hi pad from
    one column inside the interior edge when that edge is vacuum, and its
    docstring states the bound: the rasterizer's hi-face shortfall for a single
    box is "deterministically one node ... never more". That is true of the
    half-open ``[lo, hi)`` rule on its own. It stopped being true once grid
    sizing could invent a SECOND empty node -- ``ceil`` of a ratio one ULP
    above an integer allocated a cell no declared Box reaches -- and the
    fallback then found vacuum in both columns it inspects, gave up, and filled
    the whole absorber with vacuum.

    So this asserts the bound the fallback documents rather than the arithmetic
    that broke it: any route that leaves more than one unfilled interior node
    between a declared structure and a HI face's pad is caught here, whatever
    produced it.

    **What is checked, exactly**: hi faces only, and
    the PROJECTED presence profile along the axis -- ``mask.any`` over the
    other two -- so a per-column shortfall inside a shape that reaches the
    face somewhere is not detected. A cylinder touching the face at its apex
    is filled there and short in its neighbouring columns, and this reports
    nothing.

    Per-column DETECTION would be cheap: the last present index per column is
    one device-side reduction to a 2-D array, the same order of work as the
    projection. Per-column ADJUDICATION is what is missing. The declared reach
    is known only per SHAPE, from its bounding box, so every column of that
    cylinder would be scored against a face only its apex was declared to
    touch, and the check would fire on a correctly realized shape. Detecting
    more than can be adjudicated turns a fact check into a false alarm, so the
    projection stands until there is a per-column declared extent to score
    against.

    The hi-face asymmetry is the rasterizer's, not an oversight. The half-open ``[lo, hi)`` rule costs the
    hi face a node and costs the lo face nothing, so a shortfall at a lo face
    is not a rounding artifact; and ``extend_cpml_pad_materials`` fills a lo
    pad by replicating the boundary node itself, which carries whatever the
    structure put there. A five-node gap at a lo face is therefore silent
    here. That is a declared gap, and replicating vacuum into the pad in front
    of it is right.

    **A deliberately different predicate lives in
    ``rfx.geometry.smoothing.smoothed_shape_pairs``**.
    That one decides whether to CONTINUE a shape into a pad, and it asks about
    the REALIZED interior-edge node on both faces with a sub-cell tolerance.
    This one decides whether a shortfall is a DEFECT, and asks about the
    DECLARED face, because the invariant is "declared reaches the face but
    realized does not" -- scoring that against the realized edge would compare
    a thing with itself. The two cannot be made to agree everywhere and that
    module's ``_PAD_REACH_TOL_CELLS`` comment already records why: one rule is
    a cell-centre test and the other is sub-cell. Where they differ, the
    smoothing predicate governs what the smoothed lane solves and this one
    governs whether the staircase lane's pad fill is trustworthy.

    Two conditions, and both are needed. The structure must be DECLARED out to
    the face -- a box that stops short of it is the overwhelmingly common air
    gap before an absorber, which is left alone and correctly replicates plain
    vacuum -- and its realized mask must then stop more than one node short.

    Checked only where the shape states a declared span. Every geometry entry
    class in the package has ``bounding_box`` today -- Box, Cylinder, Sphere,
    PolylineWire, Via, MeshShape, CurvedPatch -- and ``union``/``difference``
    in ``rfx.geometry.csg`` are FUNCTIONS over masks, not entry classes, so
    nothing currently reaches the skip. It is kept as
    the contract for a future shape that cannot state one, because a reach
    test needs a declared extent and there is no honest default for a shape
    without one.

    Two bounding boxes in the tree are not provably TIGHT, which is a
    different risk and the live one: ``rfx/geometry/curved.py`` clamps its arc
    height, and ``rfx/geometry/via.py`` uses ``pad_radius``. A box wider than
    the shape makes this check think a structure was declared out to a face it
    does not reach, which would be a false report rather than a missed one.
    Neither appears in a pad-touching fixture today.

    *record*, when given a list, makes this REPORT instead of raise: each
    shortfall is appended as a dict and the caller decides what to do with it.
    ``fidelity_report`` passes one, because an audit whose job is to show the
    difference between the declared and the realized model must show this
    difference too rather than refuse to run.
    """
    import numpy as _np

    if mask is None or domain is None:
        return
    if getattr(mask, "shape", None) is None or len(mask.shape) != 3:
        return
    bounds = declared_bounds(shape)
    if bounds is None:
        return
    _, declared_hi = bounds

    pads = tuple(getattr(grid, f"pad_{axis}_{side}")
                 for axis in "xyz" for side in ("lo", "hi"))
    eps = float(_np.finfo(float).eps)
    for axis in range(min(3, len(domain), len(declared_hi))):
        lo_pad, hi_pad = pads[2 * axis], pads[2 * axis + 1]
        if hi_pad <= 0:
            continue
        face = float(domain[axis])



        if float(declared_hi[axis]) < face - 8.0 * eps * max(1.0, abs(face)):
            continue
        n_int = mask.shape[axis] - lo_pad - hi_pad
        if n_int <= shortfall_limit + 1:
            continue




        others = tuple(a for a in range(3) if a != axis)
        profile = _np.asarray(mask.any(axis=others)).astype(bool)
        profile = profile[lo_pad:lo_pad + n_int]
        if not profile.any():
            continue
        empty_tail = int(n_int - 1 - _np.flatnonzero(profile)[-1])
        if empty_tail <= shortfall_limit:
            continue
        axis_name = "xyz"[axis]
        declared = float(domain[axis])
        if is_tracer(grid.cells(axis)):
            from rfx.preflight._not_judged import not_judged
            not_judged(None, "report_pad_fill")
            continue
        widths = _np.asarray(grid.cells(axis))[lo_pad:lo_pad + n_int - 1]
        declared_cells = float(_np.interp(declared, _np.r_[0., _np.cumsum(widths)],
                                          _np.arange(n_int)))
        if record is not None:
            record.append(dict(
                entity=name, shape=shape, axis=axis_name, face=f"{axis_name}-hi",
                empty_interior_nodes=empty_tail,
                allowed_empty_interior_nodes=shortfall_limit,
                declared_extent_m=declared,
                declared_cells=declared_cells,
                interior_nodes=n_int,
                last_filled_interior_node=n_int - 1 - empty_tail,
                pad_cells=int(hi_pad),
            ))
            continue
        raise PadFillShortfall(
            f"{name!r} is declared out to the {axis_name}-hi face but its "
            f"rasterized mask stops {empty_tail} interior nodes short of it, "
            f"and that face carries a {hi_pad}-cell absorber pad which is "
            f"filled by replicating from the interior edge. One node short is "
            f"the documented half-open [lo, hi) Box shortfall and is repaired"
            f"; {empty_tail} is not, so the pad would be filled with "
            f"vacuum and the structure would end in a facet inside its own "
            f"absorber.\n"
            f"  declared {axis_name} extent: {declared * 1e6:.4f} um "
            f"= {declared_cells!r} cells on this axis\n"
            f"  interior nodes on {axis_name}: {n_int}; "
            f"last filled: {n_int - 1 - empty_tail}\n"
            f"Likeliest cause: the grid was sized with one cell more than the "
            f"declared length reaches. rfx.grid.cells_spanning absorbs that; "
            f"if this fires with it in place, the extra node came from "
            f"somewhere else and the cause is worth finding before it is "
            f"suppressed."
        )


def extend_cpml_pad_materials(
    eps_r: jnp.ndarray,
    sigma: jnp.ndarray,
    mu_r: jnp.ndarray,
    plx: int, phx: int,
    ply: int, phy: int,
    plz: int, phz: int,
    dispersion_pole_mask: jnp.ndarray | None = None,
    chi3: jnp.ndarray | None = None,
):
    """Extend eps_r/sigma/mu_r into the CPML padding so guided modes see an
    impedance-matched absorber. Each CPML face copies
    the interior-edge slice outward, as if the geometry continued beyond
    the domain.

    Single shared implementation for the uniform (``rfx/api/_compile.py``) and non-uniform
    (``rfx/runners/nonuniform.py``) assemblers, so their pad-extension rules cannot drift independently.

    **Hi-face fallback.** ``rfx.geometry.csg.Box``'s volume-branch
    rasterization is deliberately half-open, ``[lo, hi)``, over node
    coordinates (see that class's docstring — the convention is load-
    bearing across the package, e.g. every WR-90 aperture/iris
    measurement). Its documented consequence is that the ``hi`` face of a
    box "contributes no node": a structure whose hi face lands on (or
    inside) the domain's last interior node loses exactly that one node
    from its own rasterized mask. The naive interior-edge source for a hi
    pad — literally the outermost interior column — therefore reads
    vacuum for such a structure even though its real material sits one
    column further in, and copying that vacuum outward gives the pad a
    Fresnel step instead of a match (measured on the fixture: x-lo
    pad eps_r 4.0, x-hi pad eps_r 1.0, for a slab spanning the full x
    extent).

    The fix does NOT touch the rasterizer (out of scope — it would move
    geometry everywhere in the package, and the convention is correct and
    intentional for the shape mask itself). Instead, per transverse cell:
    if the naive interior-edge column is vacuum (``eps_r==1 & sigma==0 &
    mu_r==1``) but the column immediately inside it is not, replicate from
    that inner column instead. This is bounded to exactly one column
    inward — the rasterizer's hi-face shortfall for a single box is one
    node (Box docstring: "the shortfall is entirely at the hi face"), and
    that "never more" is CHECKED at assembly rather than assumed, by
    :func:`assert_declared_span_is_filled` (it was an assumption
    about the rasterizer, and grid sizing broke it from outside) — so a
    genuine multi-cell vacuum buffer
    between a structure and the CPML pad (the overwhelmingly common case:
    almost every example leaves an air gap before the absorber) is left
    completely alone and still replicates plain vacuum, exactly as before.
    An unbounded backward scan for "the last non-vacuum column" was
    considered and rejected: it would bridge that common air gap and smear
    an unrelated interior structure's material into the pad.

    **What guarantees that bound.** The bound is asserted:
    :func:`assert_declared_span_is_filled` runs at assembly and raises when
    a structure declared out to a padded face is rasterized more than one
    node short of it, whatever produced the gap. The "never more" above is
    therefore a checked precondition of this fallback, not a belief about
    its caller.

    **Repair the dropped node as well as the pad.** Writing only to the pad leaves the dropped node as vacuum, a
    one-cell film between the structure and its matched absorber:
    ``[material][vacuum][pad = material]``. Measured on a 1-D plane-wave
    fixture (eps_r=4 filling the domain, reflection isolated by field-level
    DFT subtraction against the same fixture with the box drawn half a cell
    past the face, so only that node differs): ``|r|`` = 0.238 at rfx's own
    default mesh ``dx = c0/freq_max/20`` (20 cells/lambda0), 0.191 at 30,
    0.083 at 60, 0.032 at 120 — matching thin-film theory
    ``2*pi*(dx/lambda0)*(eps_m-1)/(2*sqrt(eps_m))`` to within 22 % over the
    range and 0.8 % at the default. The error GROWS as the mesh coarsens,
    the opposite of the direction a convergence check looks in.

    Where the fallback fires, ``src`` is therefore written to the outermost
    interior column as well as to the pad. That is what makes the hi face
    behave like the lo face: ``_extend_lo`` replicates the boundary node
    itself, so its pad and its boundary node cannot disagree by
    construction. It inherits the one-column bound above unchanged, so a
    genuine air gap is still not bridged, on either side of the boundary.
    Where the fallback does NOT fire the write is value-for-value what is
    already there — ``run()`` is byte-identical for geometry that does not
    touch a face (verified over PEC / CPML / lossy+CPML / mu_r+CPML /
    non-uniform+CPML / periodic-mixed, SHA-256 over raw field bytes).

    This is deliberately NOT a rasterizer change: the half-open convention
    is load-bearing (see the ``Box`` docstring), and the defect is not even
    Box-specific — ``Sphere`` and ``Cylinder`` have closed axis predicates
    and reach the same state through the float32 knife edge instead, which
    an array-pattern repair covers and a rasterizer edit would not.

    **Do not extend dispersion-pole masks into CPML pads.** Extending Debye/Lorentz masks to match an edge-touching
    material across the band turns a stable simulation
    into a divergent one for an edge-touching structure carrying a
    high-Q Lorentz pole (Q~60): the same 20,000-step fixture that decays
    with statics-only extension and without extension
    (last/mid energy ratio 0.12–0.16) grows without bound once the pole
    mask is also extended (last/mid ratio 649, no NaN and no exception —
    values stay finite and simply grow, so nothing downstream flags it).
    Extending the pole alone, on top of an otherwise-unpatched static
    extension, reproduces the divergence; the static extension alone,
    with the same high-Q pole left un-extended in the interior, decays
    cleanly. Do not re-add pole-mask extension here without a stability
    argument for the resonant-pole-in-a-CPML-pad regime — see the physics-level regression lock in
    ``tests/unit/boundaries/test_cpml_pad_material_extension.py``, which reds if pole
    extension is naively reintroduced.

    **Pole-carrying columns get NO hi-face fallback promotion.**
    Promoting a dispersive structure's statics alone at the hi face gives the pad and the dropped boundary node eps_inf
    without its poles, a material absent from the declared model. Measured on a committed observable: a face-touching
    Debye slab's differentiable recovery moved from its pinned
    delta_eps 3.330 (11% err) to 3.969 (32%, past the 20% gate), and a
    controlled pad-rule swap (geometry, observation and optimizer held
    fixed) toggled the result between the two states digit-for-digit.
    So when ``dispersion_pole_mask`` marks the fallback's SOURCE (inner)
    column as pole-carrying, the promotion and the boundary write
    are suppressed for that transverse cell: the hi pad takes the naive
    outer-column copy (background) and the dropped node stays as
    rasterized. Lo faces are deliberately NOT gated: the
    lo pad replicates a boundary column the material genuinely occupies.
    The discriminator's identity arm measured that removing it too moves
    the same recovery's tau to
    64% error — "less pad material" is not automatically better; the
    committed envelopes pin the lo-statics state. Callers that pass no mask allow hi-face fallback promotion.

    Parameters
    ----------
    dispersion_pole_mask : bool array or None
        OR of every Debye/Lorentz per-pole mask on the same padded grid
        as the material arrays, or None when the simulation declares no
        dispersive material (or a caller deliberately wants the ungated
        rule, e.g. the factorial harness). The mask is replicated
        through the same lo/hi passes as the statics (as ``poleish``
        below), so a LO-pad copy of a pole-carrying column also refuses a
        later axis's hi-face promotion — without that, the y/z corner
        pads would promote the lo-pad chimera copy and realize a state
        the pinned pipeline never had.

    chi3 : float array or None
        Kerr susceptibility on the same grid, continued by the same rule: a Kerr
        body that ends on a face then meets no step from chi3 to a linear medium
        there. A cell with ``chi3 != 0`` does not count as vacuum.

    Returns
    -------
    (eps_r, sigma, mu_r), followed by chi3 when it is given
    """
    arrays = [eps_r, sigma, mu_r] + ([] if chi3 is None else [chi3])
    poleish = dispersion_pole_mask

    def _vacuum(e, s, m, *kerr):
        empty = (e == 1.0) & (s == 0.0) & (m == 1.0)
        return empty & (kerr[0] == 0.0) if kerr else empty

    def _extend_lo(arrays, poleish, pad_lo, lo_src, lo_dst):
        if pad_lo <= 0:
            return arrays, poleish
        arrays = [a.at[lo_dst].set(a[lo_src]) for a in arrays]
        if poleish is not None:
            poleish = poleish.at[lo_dst].set(poleish[lo_src])
        return arrays, poleish

    def _extend_hi(arrays, poleish, n, pad_lo, pad_hi,
                   outer_sl, inner_sl, dst_sl):
        if pad_hi <= 0:
            return arrays, poleish
        outer_vac = _vacuum(*(a[outer_sl] for a in arrays))
        use_inner = None
        if n - pad_lo - pad_hi >= 2:
            inner_vac = _vacuum(*(a[inner_sl] for a in arrays))
            use_inner = outer_vac & (~inner_vac)
            if poleish is not None:









                use_inner = use_inner & (~poleish[inner_sl])
        new_arrays = []
        for a in arrays:
            src = a[outer_sl]
            if use_inner is not None:
                src = jnp.where(use_inner, a[inner_sl], src)











                a = a.at[outer_sl].set(src)
            new_arrays.append(a.at[dst_sl].set(src))
        if poleish is not None:










            psrc = poleish[outer_sl]
            if use_inner is not None:
                psrc = jnp.where(use_inner, poleish[inner_sl], psrc)
                poleish = poleish.at[outer_sl].set(psrc)
            poleish = poleish.at[dst_sl].set(psrc)
        return new_arrays, poleish


    arrays, poleish = _extend_lo(
        arrays, poleish, plx, np.s_[plx:plx + 1, :, :], np.s_[:plx, :, :])
    nx = arrays[0].shape[0]
    arrays, poleish = _extend_hi(
        arrays, poleish, nx, plx, phx,
        np.s_[nx - phx - 1:nx - phx, :, :],
        np.s_[nx - phx - 2:nx - phx - 1, :, :],
        np.s_[nx - phx:nx, :, :],
    )


    arrays, poleish = _extend_lo(
        arrays, poleish, ply, np.s_[:, ply:ply + 1, :], np.s_[:, :ply, :])
    ny = arrays[0].shape[1]
    arrays, poleish = _extend_hi(
        arrays, poleish, ny, ply, phy,
        np.s_[:, ny - phy - 1:ny - phy, :],
        np.s_[:, ny - phy - 2:ny - phy - 1, :],
        np.s_[:, ny - phy:ny, :],
    )


    arrays, poleish = _extend_lo(
        arrays, poleish, plz, np.s_[:, :, plz:plz + 1], np.s_[:, :, :plz])
    nz = arrays[0].shape[2]
    arrays, poleish = _extend_hi(
        arrays, poleish, nz, plz, phz,
        np.s_[:, :, nz - phz - 1:nz - phz],
        np.s_[:, :, nz - phz - 2:nz - phz - 1],
        np.s_[:, :, nz - phz:nz],
    )

    return tuple(arrays)


def unpadded_high_walls(grid):
    """Global non-periodic high faces without an absorber allocation."""
    if grid is None:
        return (False, False, False)
    return tuple(a not in getattr(grid, "periodic_axes", "")
                 and getattr(grid, f"pad_{a}_hi", None) == 0
                 for a in "xyz")


def fine_high_walls(grid, config):
    """Global walls reached by the fine cell centres of a subgrid."""
    coarse = coords_from_uniform_grid(grid)
    starts = (config.fi_lo, config.fj_lo, config.fk_lo)
    ends = (config.fi_hi, config.fj_hi, config.fk_hi)
    counts = (config.nx_f, config.ny_f, config.nz_f)

    offsets = tuple(float(nodes[start]) for nodes, start in zip(coarse[:3], starts))
    fine = coords_from_fine_grid(*counts, float(config.dx_f), *offsets)
    return tuple(wall and end == grid.shape[a]
                 and float(fine[a][-1]) > float(coarse[a][-1])
                 for a, (wall, end) in enumerate(zip(unpadded_high_walls(grid), ends)))
