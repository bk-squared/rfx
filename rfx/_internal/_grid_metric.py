"""The one metric contract both grid classes answer to.

Step 0a of the NU grid core change: two metrics, one table. Nothing here is imported by the solver kernels —
this module is the place the CONVENTION is written down once, plus the two
small pure helpers the accessors on :class:`rfx.grid.Grid` and
:class:`rfx.nonuniform.NonUniformGrid` share.

Why it exists
-------------
rfx keeps two grids. ``Grid`` carries one scalar ``dx``; ``NonUniformGrid``
carries per-cell arrays AND a scalar ``dx`` that means "the boundary cell".
A consumer that reads the scalar is right on a uniform mesh and silently
wrong on a graded one wherever the local cell differs from the boundary
cell. The accessors below give a consumer one place to ask, and this module
records which metric each consumer is entitled to.

Axis naming
-----------
``axis`` is ``"x"``, ``"y"`` or ``"z"``; the integers ``0``, ``1``, ``2`` are
accepted for callers that already hold a component axis. Anything else is a
``ValueError`` — there is no default axis.

Index origin
------------
Every array an accessor returns is indexed on the FULL PADDED axis: index 0
is the first absorber/pad cell, and the array length is the grid's ``n``
along that axis. This is the indexing ``dx_arr`` / ``dy_arr`` / ``dz`` and
``inv_dx`` / ``inv_dx_h`` already use, so an index taken from
``position_to_index`` indexes them all the same way.

The first INTERIOR entry sits at ``pad_<axis>_lo``. Physical coordinates are
measured from that first interior NODE, the convention
``coords_from_uniform_grid`` and ``coords_from_nonuniform_grid`` both use::

    node_of(axis, pad_lo) == 0.0
    index_of(axis, node_of(axis, i)) == i

and ``node_of`` equals the corresponding entry of the coordinate spine. On an
axis with no pad (``pad_lo == 0``) ``node_of(axis, i)`` is the bare closed
form ``i * dx``.

The round trip holds where both halves are defined, and that range differs
between the two classes. ``Grid.index_of`` addresses the whole padded axis,
so the identity holds for every ``i`` in ``[0, n)``. The graded class
resolves a coordinate against the INTERIOR edge list, so it holds for ``i``
in ``[pad_lo, n - pad_hi)`` -- a node inside an absorber pad has no interior
edge to match. Outside that range both classes raise rather than answer;
neither clamps. (The legacy ``position_to_index`` does clamp; 0b retires it.)

The LAST entry of ``cells(axis)`` is a node-provider, not physical extent.
``NonUniformGrid`` appends one duplicate boundary cell so ``N`` cells are
bounded by ``N+1`` E nodes (``_append_bounding_node``); the uniform
``Grid`` allocates the same extra node through its ``+1`` fence-post term.
``sum(cells(axis))`` therefore OVERSHOOTS the realized wall-to-wall extent by
that one cell on both classes. Read extents from ``node_of``, or from
``rfx.nonuniform.interior_cells``, never from the sum.

The two metrics, and the end entries
------------------------------------
``d = cells(axis)`` are the PRIMAL cell widths (length ``N``).
``dual = duals(axis)`` are the DUAL spacings an E node's material acts over::

    dual[0] = d[0]
    dual[k] = (d[k-1] + d[k]) / 2            for k >= 1

A periodic axis has no wall at node 0: its last cell lies behind it, and
``dual[0] = (d[N-1] + d[0]) / 2`` (:func:`seam_dual`), the same for an axis
the step wraps with its pads. ``NonUniformGrid.closes_seam`` says for which
axis a reader closes the line, and every reader of a dual width asks it.

The two inverse-metric arrays the stencil carries are derived from those,
with one end entry each overridden (``_profile_to_inv_arrays``, CORE-C2)::

    inv_d_h = 1 / d        except   inv_d_h[N-1] = 0
    inv_d_e = 1 / dual     except   inv_d_e[0]   = 1 / d[0]

``inv_d_h[N-1] = 0`` is the forward difference having no ``d[N]`` to reach;
``inv_d_e[0] = 1/d[0]`` is the backward-difference boundary, and it is the
same number ``1/dual[0]`` would give because ``dual[0] = d[0]``.
On a periodic axis neither end is overridden: ``inv_d_h = 1/d`` and
``inv_d_e = 1/dual`` at every node.

Bit-for-bit, the reproducing spelling is ``_profile_to_inv_arrays(cells)``
and NOT ``1/duals``: the inverse arrays are built by ``2/(d[k-1]+d[k])`` in
float32, while ``duals`` is ``(d[k-1]+d[k])/2`` in float64 and a float32
reciprocal of it need not land on the same bits. ``duals`` is spelled as the
mean rather than as ``1/inv_d_e`` so a constant axis returns the cell size
exactly (``0.5*(d+d) == d`` in floating point; ``1/(2/(d+d))`` need not be).

Who is entitled to which metric
-------------------------------
Every row was read at the site named, not taken from the design note.

=========================  =========================================  ==================================
consumer                   site                                       metric
=========================  =========================================  ==================================
H update                   ``core/yee.update_h_nu`` via ``inv_d*_h``  PRIMAL on the difference axis
E update                   ``core/yee.update_e_nu`` via ``inv_d*``    DUAL on the difference axis
current-source ``dV``      ``nonuniform.make_current_source``  PRIMAL on the component's own
                                                                      axis, DUAL on the two transverse
lumped port sigma          ``sources.sources.port_sigma``      same mixed rule
                                                                      (``port_d_parallel`` primal,
                                                                      ``port_dual_transverse`` dual)
lumped R / C fold          ``lumped.setup_rlc_materials``             same mixed rule
surface-impedance sheet    ``materials.thin_conductor``               DUAL along the sheet NORMAL
                           ``.SheetImpedanceSpec``             (``sigma_sheet = G / d_dual``)
node positions             ``geometry.rasterize_grid``                PRIMAL cumulative sum; a
                           ``._axis_node_positions``     constant axis takes the closed
                                                                      form ``(i - pad) * dx``
CPML sigma / kappa         ``boundaries.cpml._grid_spacings`` and     x and y: the ONE scalar each,
                           the ``CPMLAxisParams`` built beside it     on BOTH faces. z: the cell
                                                                      array's two ends (G11)
waveguide-port injection   ``nonuniform``                            PRIMAL at the H plane, DUAL at
                           ``._waveguide_port_axis_metrics``, used    the E plane, on the port's own
                           by ``run_nonuniform``'s H/E apply steps    propagation axis
periodic axis              ``grid.Grid``, ``NonUniformGrid``;        N cells over the period, no pads or
                           ``core.yee`` roll                          duplicate endpoint; DUAL at node 0
                                                                      from the last and the first cell.
                                                                      Full-period sums count N;
                                                                      index_of wraps modulo N (L -> 0).
=========================  =========================================  ==================================

The CPML row is the one open defect left in this table; it is listed as what
the code does now, not as what it is entitled to.

Each half of the waveguide port's one-sided TFSF boundary reads the plane it acts on. The half-cell reference shift
still stores the boundary scalar as ``cfg.dx`` (``sources.waveguide_port``, at config build), so a port in a refined
band shifts by half the boundary cell where its own half-cell is smaller. On the WR-90 band that is 2.16, 3.55 and 4.74
degrees of phase at 8.2, 10.3 and 12.4 GHz. It does not reach a normalized S-parameter.

The CPML row is the one worth reading twice, because the gap is narrower than
"one scalar everywhere". Four of the six per-face slots are filled from two
numbers: ``dx_x_lo`` and ``dx_x_hi`` both take ``grid.dx``, ``dx_y_lo`` and
``dx_y_hi`` both take ``grid.dy``. The z pair does NOT: ``dz_lo`` and
``dz_hi`` are read from the first and last entries of the cell array, so the
z faces are already calibrated on the cells that sit under them. G11 is
therefore about x and y, and 0b fills those four slots from
``boundary_cell(axis, side)``.

Two places where a site differs from the design note's one-line summary of
it. Recorded, not changed (0a moves no consumer):

* The note's fact table says "source ``dV`` and RLC the primal". Both sites
  are MIXED, not primal: primal on the component's own axis and DUAL on the
  two transverse axes (``nonuniform.make_current_source``;
  ``lumped.setup_rlc_materials``). The primal half of that sentence is the
  own-axis half.
* Two consumers reach the dual rule through the float32 store widened back
  to float64 (``sources.sources._nu_cell_arrays``,
  ``sources.msl_port._axis_dual_size``) rather than through the float64 spine
  ``cells`` returns. On a graded fixture the two disagree at a few nodes in
  the last float32 bits; see the test module for the measured figure.

``NODE_TIE_REL`` is the fraction of the local cell size within which node-distance differences count as ties.
"""

from __future__ import annotations

from rfx.errors import AccuracyWarning
import numpy as np

AXES = ("x", "y", "z")

DECLARED_SPAN_TOL_M = 1e-12

NODE_TOUCH_REL = 1e-3

SAME_CELL_RTOL = 1e-9


def normalize_axis(axis) -> int:
    """``"x"``/``"y"``/``"z"`` or ``0``/``1``/``2`` to an axis index.

    Rejects everything else, including ``None`` and a bare bool. There is no
    default axis: a consumer that does not know which axis it is asking about
    is the bug this interface exists to remove.
    """
    if isinstance(axis, str):
        key = axis.lower()
        if key in AXES:
            return AXES.index(key)
        raise ValueError(
            f"axis must be one of {AXES} or 0/1/2, got {axis!r}"
        )
    if isinstance(axis, bool):
        raise ValueError(f"axis must be one of {AXES} or 0/1/2, got {axis!r}")
    if isinstance(axis, (int, np.integer)):
        if 0 <= int(axis) <= 2:
            return int(axis)
        raise ValueError(
            f"axis index must be 0, 1 or 2, got {int(axis)}"
        )
    raise ValueError(f"axis must be one of {AXES} or 0/1/2, got {axis!r}")


def axis_name(axis) -> str:
    """The ``"x"``/``"y"``/``"z"`` spelling of ``axis``, for messages."""
    return AXES[normalize_axis(axis)]


NODE_TIE_REL = 1e-9
COORDINATE_TIE_EPS = 16 * float(np.finfo(np.float32).eps)


class Float32WidthResolutionWarning(AccuracyWarning):
    """Float32-valued widths can place a declared face beyond the node band."""


def node_tie_tol(x, d_local, dtype=np.float64):
    """Metre band for a declared coordinate on a solver node line.

    Float32 width and coordinate rounding grow with distance from the
    interior origin. Cap the coordinate term at 0.0005 local widths.
    The same band applies to float32 and float64. When float32 spacing
    approaches the cap, shifting the origin closer may be necessary.
    """
    from rfx.core.jax_utils import is_tracer
    if is_tracer(x) or is_tracer(d_local):
        import jax.numpy as xp
    else:
        xp = np
    rel = max(COORDINATE_TIE_EPS, 16 * float(np.finfo(dtype).eps))
    return NODE_TIE_REL * d_local + xp.minimum(rel * abs(x), 0.5 * NODE_TOUCH_REL * d_local)


def surface_tie_tol(reach, *coords):
    """Metre band of a curved surface: ``node_tie_tol`` at its farthest coordinate.

    ``reach`` is the largest distance of the shape from the origin along an
    axis; the local width is the smallest spacing of the sampled ``coords``.
    """
    import jax.numpy as jnp
    from rfx.core.jax_utils import is_tracer
    xp = jnp if any(is_tracer(c) for c in coords) else np
    steps = [xp.min(xp.abs(c[1:] - c[:-1])) for c in coords if len(c) > 1]
    width = reach
    if steps:
        width = steps[0]
        for step in steps[1:]:
            width = xp.minimum(width, step)
    return node_tie_tol(reach, width)


def at_or_above_face(coords, face, d_local):
    """An on-plane sample belongs to the volume above the plane."""
    return coords >= face - node_tie_tol(face, d_local, coords.dtype)


def half_open_volume_mask(coords, lo, hi, d_local):
    """Half-open Box volume window with an on-lattice band.

    Shift each face down by its ``node_tie_tol``: a low face a few
    ULP above its sample includes it, and a high face a few ULP above its
    sample excludes it. ``d_local`` is the caller's local cell width (a
    scalar or one width per sample). Arithmetic stays in numpy or traced
    JAX according to the input arrays; no host conversion is performed.
    """
    return at_or_above_face(coords, lo, d_local) & ~at_or_above_face(coords, hi, d_local)


def round_volume_mask(lines, widths, offsets, radius):
    """Samples inside or on a round surface.

    The surface is closed, so a body with a sample on it stays symmetric.
    Each component of the distance has its own local roundoff band, taken at the
    farthest coordinate it can round, which is the same on both sides. Squares and
    their sum round by up to two float32 epsilons more, capped like that band.
    """
    import jax.numpy as jnp
    from rfx.core.jax_utils import is_tracer
    xp = jnp if any(is_tracer(v) for v in (*lines, *widths, *offsets)) else np
    distance2 = 0.
    cell = widths[0]
    for line, width, offset in zip(lines, widths, offsets):
        reach = abs(line - offset) + abs(offset)
        distance2 = distance2 + xp.maximum(abs(offset) - node_tie_tol(reach, width, line.dtype), 0.)**2
        cell = xp.minimum(cell, width)
    least = jnp.minimum if is_tracer(radius) or is_tracer(cell) else np.minimum
    rounding = least(2. * float(np.finfo(np.float32).eps) * radius, 0.5 * NODE_TOUCH_REL * cell)
    return distance2 <= (radius + rounding)**2


def cell_at(nodes, d, pos: float, *, grid=None, axis=0) -> float:
    """Size of the cell containing (or nearest to) physical position ``pos``.

    With ``grid`` a position outside the period of a periodic ``axis`` is taken back into it: just below
    node 0 lies the last cell.
    """
    if 'xyz'[axis] in getattr(grid, 'periodic_axes', ''):
        pos = pos % float(grid.domain[axis])
    x = np.asarray(nodes, dtype=np.float64)
    dd = np.asarray(d, dtype=np.float64)
    if x.size == 0:
        return 1.0
    k = int(np.clip(np.searchsorted(x, pos, side="right") - 1, 0, dd.size - 1))
    return float(dd[k])


def nearest_node_index(nodes, x: float, d_local: float, *, xp=None) -> int:
    """Index of the node nearest ``x`` -- the one tie rule.

    ``nodes`` is an ascending node line (any origin); the answer indexes it.
    ``d_local`` is the cell ``x`` lies in (``rasterize_grid._local_cell``).

    The rule: the NEAREST node by float64 distance; when the two nearest
    distances agree within ``node_tie_tol``, the LOWER node. It
    is the sheet snap's rule (``_nearest_plane`` calls this function),
    so a port, source or probe and a sheet declared at the same coordinate
    land on the same node bit for bit, on a constant axis and a graded one.
    Always a valid index: a coordinate outside the line gets the end node.
    ``xp`` supplies the array backend for traced geometry; the default host
    path uses float64 distances and returns a Python integer.
    """
    if xp is not None:
        line = xp.asarray(nodes)
        dist = xp.abs(line - x)
        k = xp.argmin(dist)
        prev = xp.maximum(k - 1, 0)
        return xp.where((k > 0) & (xp.abs(dist[prev] - dist[k])
                                  <= node_tie_tol(x, d_local, line.dtype)), prev, k)
    dtype = np.result_type(np.asarray(nodes).dtype, np.float32)
    line = np.asarray(nodes, dtype=np.float64)
    dist = np.abs(line - float(x))
    k = int(np.argmin(dist))
    if k - 1 >= 0 and abs(dist[k - 1] - dist[k]) <= node_tie_tol(x, d_local, dtype):
        k -= 1
    return k


def nearest_uniform_index(ratio) -> int:
    """Snap an already-divided coordinate, preserving the caller's division.

    Use the same distance comparison as a graded node line, without a
    finite line's endpoint clamp. Padding and periodic wrapping belong to
    the caller. Conversion happens only after the input-dtype division.
    """
    from math import floor
    lower = floor(ratio)
    delta = 2.0 * (float(ratio) - lower) - 1.0
    return lower + int(delta > node_tie_tol(float(ratio), 1.0))


def seam_dual(cells):
    """The dual width at node 0 of a closed axis, as a one-entry array: half of the last cell and half of the first."""
    return 0.5 * (cells[-1:] + cells[:1])


def dual_spacings_from_cells(cells: np.ndarray) -> np.ndarray:
    """``dual[0] = d[0]``, ``dual[k] = (d[k-1]+d[k])/2`` on the host.

    Same rule as ``rfx.nonuniform.e_node_dual_spacings``, kept in float64 and
    in numpy: this is the host-side accessor spelling, the other is the
    solver-facing one that rounds to float32 through ``jnp``. Written as the
    mean rather than as ``1/inv_d_e`` so a constant axis returns the cell
    size bit-exactly.
    """
    d = np.asarray(cells, dtype=np.float64)
    if d.size == 0:
        return d.copy()
    dual = np.empty_like(d)
    dual[0] = d[0]
    if d.size > 1:
        dual[1:] = 0.5 * (d[:-1] + d[1:])
    return dual


def cells_crossed(cells, lo: float, hi: float) -> np.ndarray:
    """The interior cells a span ``[lo, hi]`` crosses, in order.

    ``cells`` are interior cell widths with the first interior node at 0. A
    cell counts as crossed when the span overlaps it by more than
    ``NODE_TOUCH_REL`` of the smallest cell, so a span that starts or ends
    on a node does not reach the cell beyond it. The S-parameter
    reference-span check and the preflight checks both read this one rule.
    """
    d = np.asarray(cells, dtype=np.float64)
    if d.size == 0:
        return d.copy()
    edges = np.insert(np.cumsum(d), 0, 0.0)
    tol = NODE_TOUCH_REL * float(np.min(d))
    crossed = (edges[:-1] < float(hi) - tol) & (edges[1:] > float(lo) + tol)
    return d[crossed]


def distinct_cell_sizes(sizes) -> list[float]:
    """The different cell sizes among ``sizes``, first occurrence first,
    two sizes being the same when they agree to ``SAME_CELL_RTOL``."""
    distinct: list[float] = []
    for v in np.asarray(sizes, dtype=np.float64).ravel():
        if not any(np.isclose(v, d, rtol=SAME_CELL_RTOL, atol=0.0)
                   for d in distinct):
            distinct.append(float(v))
    return distinct


def is_one_cell_size(sizes) -> bool:
    """``len(distinct_cell_sizes(sizes)) <= 1`` without the per-size loop.

    Every size is compared with the first, as that function does. Its loop
    grows with cells times distinct sizes: 18 s for a 2000-cell profile
    whose cells all differ, on every preflight of such a model.
    """
    s = np.asarray(sizes, dtype=np.float64).ravel()
    if s.size == 0:
        return True
    return bool(np.all(np.isclose(s, s[0], rtol=SAME_CELL_RTOL, atol=0.0)))


def field_index(grid, position, component, *, allow_in_absorber=None):
    """Resolve one Yee component, keeping displaced high-face entries inside.

    Node lookup and interior rounding stay unchanged. Both mesh types
    carry their periodic-axis record on the grid.
    """
    if allow_in_absorber is not None:
        from rfx.model.point_placement import admit_point
        admit_point(grid, position, allow_in_absorber=allow_in_absorber)
    if hasattr(grid, "position_to_index"):
        index = list(grid.position_to_index(position))
    else:
        from rfx.nonuniform import position_to_index
        index = list(position_to_index(grid, position))
    displaced = {"ex": (0,), "ey": (1,), "ez": (2,),
                 "hx": (1, 2), "hy": (0, 2), "hz": (0, 1)}
    periodic = getattr(grid, "periodic_axes", "")
    for axis in displaced[component]:
        if (grid.shape[axis] > 1 and "xyz"[axis] not in periodic
                and index[axis] == grid.shape[axis] - 1):
            index[axis] -= 1
    return tuple(index)


def image_offset(grid, axis, coordinate):
    """Cells between a declared coordinate and its stored index: one period on the upper face of a periodic axis."""
    from rfx.grid import Grid
    if not isinstance(grid, Grid) or axis == 2 and grid.is_2d:
        return 0
    ratio = coordinate / grid.dx
    return grid._rounded_index(axis, ratio, wrap=False) - grid._rounded_index(axis, ratio)


def image_offsets(grid, position):
    """:func:`image_offset` of a point along x, y and z."""
    return tuple(image_offset(grid, axis, position[axis]) for axis in range(3))


def plane_index(grid, axis, coordinate, component):
    """Index along ``axis`` (0, 1, 2) of the plane of one component, as :func:`field_index` places a point."""
    position = [0.0, 0.0, 0.0]
    position[axis] = coordinate
    return field_index(grid, tuple(position), component)[axis]
