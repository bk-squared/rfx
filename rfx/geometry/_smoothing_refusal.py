"""Admission of dielectric surfaces for subpixel averaging."""
import numpy as np

from rfx._internal._periodic import drawn_tol
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.geometry.smoothing import _get_sdf_fn


def refuse_unsmoothable_dielectrics(pairs, sim, grid):
    """Refuse a declared dielectric that subpixel smoothing cannot place.

    Called where a ``Simulation``'s declarations become smoothing operands. A
    shape with no signed distance function gives smoothing no surface: the bare
    builders paint its cell-centre mask at each E component's own index, half a
    cell off along that component's two transverse axes.
    """
    for shape, _ in pairs:
        if _get_sdf_fn(shape) is None:
            declared = getattr(shape, "declared", shape)
            raise RfxUnsupported(
                f"subpixel smoothing cannot place the dielectric {type(declared).__name__}: it has "
                "no signed distance function, so smoothing has no surface for it, and its cell "
                "staircase would sit half a cell off on each E component. Use "
                "subpixel_smoothing=False for this scene, or declare the body as a Box, Sphere "
                "or Cylinder; see docs/guides/support_matrix.md, \"Refused inputs\".")


def _fixed_and_far_end(sim, axis, grid):
    """Where the first cell that may change starts, where a body reaches the absorber, and the band of an end.

    A window fixes the cells before it only: nothing holds its total, so everything after its start can move. The
    second value is the declared length, and ``None`` where the axis has no absorber at its high side: a metal or
    magnetic wall moves with the cells and leaves a body that ends there behind. The third is the length past which a
    body leaves the model through such a wall, ``None`` on a periodic axis.
    """
    from rfx._internal._grid_metric import node_tie_tol
    from rfx.geometry.rasterize_grid import _drawn_extent
    from rfx.model.graded_admission import window_mask

    name = "xyz"[axis]
    entry = (getattr(sim, "_nominal_profiles", None) or {}).get(name)
    cells = None if entry is None else np.asarray(getattr(entry, "cells", entry), dtype=float)
    window = getattr(entry, "traced_cells", None)
    start = 0. if window is None or cells is None else float(np.sum(cells[:int(np.argmax(window_mask(window, len(cells))))]))
    drawn = _drawn_extent(grid, axis)
    if is_tracer(drawn):
        drawn = None if cells is None else np.sum(cells)
    reach = start if drawn is None else float(drawn)
    cell = float(grid.dx) if cells is None else float(np.min(cells))
    absorber = grid._axis_layout(axis)[3] > 0
    band = node_tie_tol(reach, cell)
    if drawn is None:
        return start, None, None, band
    return start, reach if absorber else None, None if absorber or name in grid.periodic_axes else reach, band


def _run_widths(grid, axis):
    _, size, pad_lo, pad_hi = grid._axis_layout(axis)
    return grid._axis_store(axis)[pad_lo:size - pad_hi - int("xyz"[axis] not in grid.periodic_axes)]


def _check_past_wall(grid, axis, high, band, refusal):
    """Refuse a run whose metal or magnetic wall reaches the end of a body that was drawn past it."""
    import jax.numpy as jnp

    from rfx._traced_check import traced_check

    def check(total):
        if float(total) > high - band:
            raise refusal

    traced_check("subpixel_smoothing", "wall inside a body", check, jnp.sum(_run_widths(grid, axis)))


def _check_far_end(grid, axis, drawn, band, body):
    """Refuse a run whose cells end more than one cell past the declared length.

    There the declared end is a plane inside the model (:func:`rfx.geometry.rasterize_grid.volume_domain_faces`), and a
    body drawn to it does not reach the absorber.
    """
    import jax.numpy as jnp

    from rfx._traced_check import traced_check
    from rfx._traced_refusal import TracedStructureRefusal

    name = "xyz"[axis]
    widths = _run_widths(grid, axis)

    def check(total, cell):
        if float(total) - drawn > float(cell) + band:
            raise TracedStructureRefusal(
                f"subpixel_smoothing with a traced d{name}_profile: the cells end at {name}={float(total):.6g} m and the "
                f"domain was declared to {drawn:.6g} m, so the absorber does not start at the declared "
                f"length, where {body} is taken to enter it. Make the declared length, and nominal_profiles if given, "
                "match the cell widths of the run.")

    traced_check("subpixel_smoothing", "end of the traced axis", check, jnp.sum(widths), widths[-1])


def refuse_smoothed_body_that_moves(sim, grid):
    """Refuse a dielectric body with a surface that a traced cell width can move the mesh away from.

    Smoothing reads a body in the metres it was drawn in, so the cells leave it behind and the derivative is not the
    one of the changed body. Without smoothing the cells of the body move with their nodes. Two bodies pass: one that
    ends before the first cell that can change, and a Box or an axial Cylinder that starts there and is drawn to the
    absorber, into which it is continued, or past a metal or magnetic wall, so that no surface is left inside.
    Returned per axis: how many cells from the low end hold such a body in place.
    """
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.geometry._smoothing_support import span
    from rfx.geometry.cross_section import section_entries
    from rfx.geometry.csg import declared_bounds
    from rfx.model.graded_admission import nominal_cells
    from rfx.model.materials import assembled_as_pec

    traced = [a for a in range(3) if hasattr(grid, "is_traced") and grid.is_traced(a)]
    if not traced:
        return {}
    entries = [e for e in section_entries(sim, grid) if not assembled_as_pec(sim, e)]
    held = {}
    for axis in traced:
        start, far, wall, band = _fixed_and_far_end(sim, axis, grid)
        name, through, last = "xyz"[axis], None, 0.
        for entry in entries:
            body = f"the {type(entry.shape).__name__} of {entry.material_name!r}"
            bounds, past = declared_bounds(entry.shape), None
            ends = [] if bounds is None else [side[axis] for side in bounds]
            unread = not ends or any(map(is_tracer, ends))
            if not unread:
                low, high = map(float, ends)
                if start > 0 and high <= start + band:
                    last = max(last, high)
                    continue
                flat = span(entry.shape, axis) is not None
                if (flat and low <= start + band and high >= (far or wall or np.inf) - band
                        and any(f"{name}_{side}" in grid.pmc_faces for side in ("lo", "hi"))
                        and _magnetic(sim._resolve_material(entry.material_name).mu_r)):
                    raise TracedStructureRefusal(
                        f"subpixel_smoothing with a traced d{name}_profile: {body} has mu_r other than 1 and passes a magnetic "
                        f"wall of the {name} axis, where its mirror image needs concrete cell widths. Use "
                        f"subpixel_smoothing=False, a metal wall, or a concrete d{name}_profile.")
                if flat and low <= start + band and far is not None and high >= far - band:
                    through, last = through or body, max(last, low)
                    continue
                if flat and low <= start + band and wall is not None and high > wall + band:
                    past, last = high, max(last, low)
                at = high if low <= start + band < high else low
            where = "has an end that cannot be read here" if unread else f"has a surface at {name}={at:.9g} m"
            declare = f"nominal_profiles={{{name!r}: NominalProfile(cells, traced_cells=(first, last))}}"
            refusal = TracedStructureRefusal(
                f"subpixel_smoothing with a traced d{name}_profile: {body} {where}, "
                "and a traced cell width can move the mesh there. Smoothing keeps "
                "the drawn coordinate, so the derivative would not be the one of the changed body. Use "
                f"subpixel_smoothing=False, where a body follows its cells. A body keeps its smoothing in two cases: "
                f"the cells up to its end stay fixed, declared with {declare}, or it is a Box or a Cylinder along "
                f"{name} that starts on fixed cells or at the low end and is drawn to the declared length at an absorber, "
                "or past a metal or magnetic wall.")
            if past is None:
                raise refusal
            _check_past_wall(grid, axis, past, band, refusal)
        if through:
            _check_far_end(grid, axis, far, band, through)
        if start > 0:
            cells = nominal_cells(grid, axis)
            held[axis] = int(np.sum(np.cumsum(cells) - cells < last - band))
    return {axis: count for axis, count in held.items() if count}


def one_with_held_cells(grid, held):
    """The number 1, whose derivative by a held cell is refused, or not a number where it cannot be refused.

    A smoothed body stays at its drawn coordinate, so the derivative by the width of a cell below it is wrong. A forward
    derivative knows the direction and stops the run. A reverse one does not know which entries are used later: the
    entries of the held cells become not-a-number, the others stay as they are.
    """
    import jax
    import jax.numpy as jnp

    from rfx._traced_check import traced_check
    from rfx._traced_refusal import TracedStructureRefusal

    def factor(widths, name):
        def check(change):
            if np.any(np.asarray(change) != 0):
                cell = int(np.argmax(np.asarray(change) != 0))
                raise TracedStructureRefusal(
                    f"subpixel_smoothing with a traced d{name}_profile: the derivative asks for a change of cell {cell}, "
                    "which lies outside traced_cells and holds a smoothed dielectric in place. Smoothing keeps the drawn "
                    "coordinate, so the derivative would not be the one of the changed body. Put every cell that changes "
                    "inside traced_cells, or use subpixel_smoothing=False.")

        def forward(_, change):
            traced_check("subpixel_smoothing", "change of a fixed cell", check, change)
            return jnp.where(change != 0, jnp.nan, 0.).astype(change.dtype)

        @jax.custom_jvp
        def one(cells):
            return jnp.ones((), cells.dtype)

        @one.defjvp
        def derivative(primals, tangents):
            change = tangents[0]
            if not is_tracer(change):
                check(change)
            marked = jax.lax.custom_linear_solve(lambda x: x, change, forward,
                                                 transpose_solve=lambda _, ct: jnp.full_like(ct, jnp.nan))
            return one(*primals), jnp.sum(marked)

        return one(widths)

    result = 1.
    for axis, count in held.items():
        low = grid._axis_layout(axis)[2]
        result = result * factor(grid._axis_store(axis)[low:low + count], "xyz"[axis])
    return result


def _bounds_overlap(bounds, box, grid):
    """Bodies that touch, within the band of a drawn end, do not overlap."""
    lo, hi = bounds
    lower, upper = box.bounding_box()
    for axis in range(2 if getattr(grid, "is_2d", False) else 3):
        a, b = float(lower[axis]), float(upper[axis])
        c, d = float(lo[axis]), float(hi[axis])
        period = float(grid.domain[axis])
        tolerance = drawn_tol(period)
        if "xyz"[axis] in grid.periodic_axes:
            shift = (c + tolerance - a) % period
            if b - a <= shift and shift + (d - c) <= period + 2 * tolerance:
                return False
        elif d <= a + tolerance or b <= c + tolerance:
            return False
    return True


def _may_overlap(shape, box, grid, permeability):
    """A traced dielectric can leave a magnetic host intact in either drawing order."""
    from rfx._traced_check import traced_check

    bounds = shape.bounding_box()
    if not any(is_tracer(x) for side in bounds for x in side):
        return _bounds_overlap(bounds, box, grid)

    def check(extent, mu):
        if float(mu) != 1. and _bounds_overlap(extent, box, grid):
            raise RfxUnsupported(
                "subpixel_smoothing cannot place a traced dielectric across a magnetic interface. "
                "Keep the bodies separate or use subpixel_smoothing=False.")

    traced_check("subpixel_smoothing", "dielectric extent beside a magnetic Box", check,
                 bounds, permeability, ordered=True)
    return False


def _covers_box(shape, other, grid):
    return all(shape.corner_lo[a] <= other.corner_lo[a] and shape.corner_hi[a] >= other.corner_hi[a]
               for a in range(2 if getattr(grid, "is_2d", False) else 3))


def _drawn_on_traced_axes(box, drawn):
    """Take back the drawn ends where traced widths decided whether the Box is continued into the absorber."""
    from rfx.geometry.csg import Box

    lo, hi = (tuple(b if is_tracer(a) else a for a, b in zip(*sides))
              for sides in ((box.corner_lo, drawn.corner_lo), (box.corner_hi, drawn.corner_hi)))
    return Box(lo, hi)


def _media(sim, entries):
    from rfx.model.materials import assembled_as_pec

    return [entry for entry in entries if not assembled_as_pec(sim, entry)]


def _first_nonbox(entries):
    from rfx.geometry.box_content import is_exact_box

    return next((entry for entry in entries if not is_exact_box(entry.shape)), None)


def _magnetic(mu):
    return is_tracer(mu) or float(mu) != 1.


def admitted_magnetic_cut(sim, grid, pairs, mode, conformal, mu_r_override):
    """The averages of the permeability where a cell holds two of them, ``None`` where none does.

    They need every medium volume to be a Box and concrete permeabilities of at least 1 around the cut. A medium with
    another shape is refused where it can meet a magnetic one, since its surface has no average.
    """
    from rfx.geometry.box_content import is_exact_box
    from rfx.geometry.cross_section import section_entries
    from rfx.geometry.magnetic_smoothing import magnetic_cut
    from rfx.geometry.smoothing import medium_key

    if not mode or mu_r_override is not None:
        return None
    entries = _media(sim, section_entries(sim, grid))
    values = [sim._resolve_material(e.material_name).mu_r for e in entries]
    if not any(map(_magnetic, values)):
        return None
    names = [f"{type(e.shape).__name__} {e.material_name!r}" for e in entries]

    def refuse(i, host, cause):
        raise RfxUnsupported(
            f"subpixel_smoothing cannot place {'' if i == host else names[i] + ' at '}the magnetic interface of "
            f"{names[host]} (mu_r). {cause}. "
            "Smoothing only eps_r can cause spurious reflection or unstable fields. Place magnetic interfaces on "
            "grid-aligned Box faces or use subpixel_smoothing=False.")

    boxes: dict = {}
    hosts: dict = {}
    for i, entry in enumerate(entries):
        if is_exact_box(entry.shape):
            boxes[i] = _drawn_on_traced_axes(pairs[i][0], entry.shape), values[i]
            hosts = {j: box for j, box in hosts.items() if not _covers_box(entry.shape, box, grid)}
            if _magnetic(values[i]):
                hosts[i] = entry.shape
            continue
        host = i if _magnetic(values[i]) else next(
            (j for j, box in hosts.items() if _may_overlap(entry.shape, box, grid, values[j])), None)
        if host is not None:
            refuse(i, host, f"{names[i]} is not a Box")
    cut = magnetic_cut(grid, list(boxes.values())) if boxes else None
    if cut is None:
        return None
    if cut.means is None:
        raise RfxUnsupported("Magnetic cuts need concrete mesh widths. Use subpixel_smoothing=False.")
    number = {i: cut.number[medium_key(values[i])] for i in boxes}
    host = next((i for i in boxes if number[i] in cut.mixed and _magnetic(values[i])), next(iter(hosts), 0))
    piece = next((i for i in boxes if number[i] in cut.mixed and number[i] != number[host]), host)
    nonbox = _first_nonbox(_media(sim, sim._geometry))
    if nonbox is not None:
        refuse(piece, host, f"{type(nonbox.shape).__name__} {nonbox.material_name!r} is not a Box")
    if mode == "kottke_pec" or conformal:
        refuse(piece, host, "kottke_pec and conformal_pec have no joint metal and magnetic cut-cell rule")
    for i in boxes:
        if number[i] in cut.around and is_tracer(values[i]):
            refuse(piece, host, f"The mu_r of {names[i]} is traced, and the average needs a concrete one")
        if number[i] in cut.around and float(values[i]) < 1.:
            refuse(piece, host, f"{names[i]} has mu_r below 1")
    return cut


def surface_at_wall(shape, wall, half, nodes, periodic_axes):
    """Whether a Box, a Cylinder or a Sphere has a surface across a wall's axis within ``half`` of it in the domain.

    A body that is symmetric about the wall is its own mirror image and has none.
    """
    from rfx.geometry._smoothing_support import span
    from rfx.geometry.csg import declared_bounds
    low, high = (np.asarray(v, dtype=float) for v in declared_bounds(shape))
    a = wall.axis
    if abs(low[a] + high[a] - 2 * wall.plane) <= 32 * half * np.finfo(np.float32).eps:
        return False
    flat = span(shape, a) is not None
    if flat and min(abs(low[a] - wall.plane), abs(high[a] - wall.plane)) > half:
        return False
    nearest = farthest = 0.
    for b in range(3):
        if b == a:
            continue
        first, last = (-np.inf, np.inf) if "xyz"[b] in periodic_axes else (nodes[b][0], nodes[b][-1])
        if high[b] < first or low[b] > last:
            return False
        centre = (low[b] + high[b]) / 2
        if span(shape, b) is None:
            nearest += max(first - centre, centre - last, 0.) ** 2
            farthest += max(centre - first, last - centre) ** 2
    if flat:
        return True
    offset = abs((low[a] + high[a]) / 2 - wall.plane)
    radius = float(shape.radius)
    return bool(offset - half <= radius and nearest <= radius ** 2 - max(offset - half, 0.) ** 2
                and farthest >= radius ** 2 - (offset + half) ** 2)
