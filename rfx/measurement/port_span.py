"""Uniformity of the field update between a port and its measurement plane."""
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxRefusal

FIELD_REACH = 2.0
_SAME = 1e-5
_NO_LOSS = 1e-6
_NO_SHARE = 1e-9
_NO_METAL = 1e-6


class PortSpan(NamedTuple):
    """The field reach and the cell in the feed gap on the way to the last measurement plane."""
    seed: tuple
    owner: str
    remedy: str
    axis: int
    feed: int
    last: int
    reach: dict
    nodes: tuple
    periods: tuple


def grid_nodes(grid):
    """``(node coordinates, periods)`` of the three axes. A periodic axis ends with the image of its first node."""
    from rfx.sources.msl_port import _msl_grid_geometry

    nodes, _ = _msl_grid_geometry(grid)
    periodic = getattr(grid, "periodic_axes", "")
    periods = tuple(float(grid.domain[a]) if "xyz"[a] in periodic else None for a in range(3))
    return tuple(at if period is None else np.append(at, at[0] + period) for at, period in zip(nodes, periods)), periods


def _before_absorber(grid, axis, at):
    """The outermost coordinates on ``axis`` that average no cell of an absorber."""
    low, high = (int(getattr(grid, f"pad_{'xyz'[axis]}_{side}")) for side in ("lo", "hi"))
    top = len(at) - 1 - high
    return (at[0] if low == 0 else (at[low] + at[low + 1]) / 2,
            at[-1] if high == 0 else (at[top] + at[top - 1]) / 2)


def connected(links, periodic):
    """Label points joined to their forward neighbours by the two arrays of links."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = np.arange(links[0].size).reshape(links[0].shape)
    pairs = []
    for axis, (link, wrap) in enumerate(zip(links, periodic)):
        if not wrap:
            link = link.copy()
            np.moveaxis(link, axis, 0)[-1] = False
        pairs.append((points[link], np.roll(points, -1, axis)[link]))
    start, end = map(np.concatenate, zip(*pairs))
    graph = coo_matrix((np.ones(start.size, bool), (start, end)), shape=(points.size,) * 2)
    return connected_components(graph, directed=False)[1].reshape(points.shape)


def chambers(metal, axis, plane, periodic):
    """Label cells joined across open faces of the section perpendicular to axis."""
    u, v = sorted({0, 1, 2} - {axis})
    wrap = periodic[u], periodic[v]
    cells = tuple(slice(None, None if w else -1) for w in wrap)
    walls = [np.take(metal[c], plane, axis=axis) for c in (v, u)]
    links = [~np.roll(face, -1, a)[cells] for a, face in enumerate(walls)]
    return connected(links, wrap)


def port_span(*, owner, remedy, axis, feed, last, conductor, ground, grid, middle):
    """Follow the field two gap heights past the strip, up to its return and clear of the absorber."""
    nodes, periods = grid_nodes(grid)
    ends = {a: (nodes[a][lo], nodes[a][hi]) for a, (lo, hi) in conductor.items()}
    normal, base = ground[0], nodes[ground[0]][ground[1]]
    far = FIELD_REACH * min(abs(face - base) for face in ends[normal])
    reach = {}
    for a, (lo, hi) in ends.items():
        left, right = (-np.inf, np.inf) if periods[a] else _before_absorber(grid, a, nodes[a])
        reach[a] = max(lo - far, left), min(hi + far, right)
    below = base <= ends[normal][0]
    reach[normal] = (base, reach[normal][1]) if below else (reach[normal][0], base)
    gap = conductor[normal][0] - 1 if below else conductor[normal][1]
    seed = tuple(gap if a == normal else middle for a in sorted(ends))
    return PortSpan(seed, owner, remedy, axis, int(feed), int(last), reach, nodes, periods)


def _rows(span, chamber, along, to_plane=False):
    """Indices along the line and across it for each cell or edge touching its chamber within reach."""
    step = 1 if span.last > span.feed else -1
    if span.axis in along:
        rows = np.arange(span.feed, span.last, step) - (step < 0)
    else:
        rows = np.arange(span.feed + step, span.last + step * to_plane, step)
    for d, a in enumerate(sorted(span.reach)):
        at, period = span.nodes[a], span.periods[a]
        low, high = span.reach[a]
        if a in along:
            place = (at[1:] + at[:-1]) / 2
        else:
            place = at if period is None else at[:-1]
            if period is None:
                chamber = np.pad(chamber, [(0, int(i == d)) for i in range(2)])
            chamber = chamber | np.roll(chamber, 1, d)
        slack = 1e-6 * np.min(np.diff(at))
        if period:
            place = low - slack + (place - low + slack) % period
        inside = (place >= low - slack) & (place <= high + slack)
        chamber = chamber & (inside[:, None] if d == 0 else inside)
    indices = list(np.nonzero(chamber))
    indices.insert(span.axis, rows[:, None])
    return tuple(indices)


def _departure(span, where, values, *, blank=None, floor=0., between=False):
    """Compare each section with the last interior one and locate the largest discrepancy."""
    rows = where[span.axis][:, 0]
    if not all(i.size for i in where):
        return None
    plain = -2 if not between and rows[-1] == span.last and len(rows) > 1 else -1
    part = values(where, plain) if callable(values) else values[where]
    xp = jnp if is_tracer(part) or is_tracer(blank) else np
    part = xp.asarray(part, dtype=float if part.dtype == bool else None)
    beside = part[plain]
    apart = xp.abs(part - beside)
    differs = apart > xp.maximum(_SAME * xp.maximum(xp.abs(part), xp.abs(beside)), floor)
    if blank is not None:
        dead = blank[where]
        differs = differs & ~(dead | dead[plain])
    here = differs.any(axis=1)
    at = span.nodes[span.axis]
    worst = xp.argmax(xp.where(differs, apart, 0))
    part = xp.abs(part) if xp.iscomplexobj(part) else part
    return (here.any(), xp.where(here, at[rows], np.inf).min(), xp.where(here, at[rows + int(between)], -np.inf).max(),
            part.ravel()[worst], part[plain, worst % part.shape[1]])


def cell_pole_rows(debye, lorentz, dt):
    """The poles of the cells as the ``(rates, coupling)`` rows of the step, with the cells that hold each."""
    from rfx.materials.relative_strength import RelativeStrength

    rows = []
    for spec, lorentzian in ((debye, False), (lorentz, True)):
        for pole, mask in zip(*spec) if spec is not None else ():
            rates: tuple
            if lorentzian:
                strength = pole.kappa.si if isinstance(pole.kappa, RelativeStrength) else pole.kappa
                half = 1 + pole.delta * dt
                rates, coupling = (2 * pole.delta * dt / half, (pole.omega_0 * dt)**2 / half), strength * dt / half * dt
            else:
                rate = dt / pole.tau
                rates, coupling = (2 * rate / (2 + rate),), pole.delta_eps * (rate / (2 + rate))
            rows.append((rates, coupling, mask))
    return rows


def other_poles(rows, where, plain):
    """1 where a place of ``where`` holds other poles than the section ``plain`` along the line, else 0.

    A sum of poles has one expansion, whatever the number and the order of its terms. So the couplings here and
    those there, taken with the opposite sign, add up to nothing at every rate, within the rounding of the numbers.
    A coupling a billion times below the largest of its row is a share left by rounding.
    """
    def read(value):
        return value[where] if np.ndim(value) else value

    here = []
    for rates, coupling, *mask in rows:
        held = 1. if not mask or mask[0] is None else read(mask[0]) != 0
        here.append((tuple(map(read, rates)), read(coupling) * held, _NO_SHARE * abs(coupling)))
    xp = jnp if any(is_tracer(v) for rates, *more in here for v in (*rates, *more)) else np
    shape = np.broadcast_shapes(*(i.shape for i in where))
    here = [(tuple(xp.broadcast_to(v, shape) for v in rates), xp.broadcast_to(coupling, shape), xp.max(least))
            for rates, coupling, least in here]
    if xp is np:
        here = [row for row in here if np.any(row[1])]
    there = [(tuple(v[plain][None] for v in rates), -coupling[plain][None], least) for rates, coupling, least in here]
    differs = xp.zeros(shape, bool)
    for rates, coupling, least in here + there:
        total = size = 0.
        for others, more, _ in here + there:
            if len(others) == len(rates):
                same = True
                for one, other in zip(rates, others):
                    same = same & (abs(one - other) <= _SAME * xp.maximum(abs(one), abs(other)))
                total, size = total + xp.where(same, more, 0.), size + xp.where(same, abs(more), 0.)
        differs = differs | ~(abs(coupling) <= least) & ~(abs(total) <= _SAME * size)
    return differs * 1.


def conducting_edges(grid, edges, periodic, sheets=None):
    """The drawn metal ``edges`` with the metal walls of the domain and, where given, the conducting ``sheets``."""
    from rfx.boundaries.pec import resolve_wall_faces, wall_edge_masks

    metal = wall_edge_masks(grid.shape, resolve_wall_faces(grid, periodic)[0])
    for masks in (edges, None if sheets is None else (sheets.mask_ex, sheets.mask_ey, sheets.mask_ez)):
        if masks is not None:
            metal = tuple(have | (more if is_tracer(more) else np.asarray(more, dtype=bool))
                          for have, more in zip(metal, masks, strict=True))
    return metal


class SolvedLine(NamedTuple):
    """What the field update reads: permittivity, conductivity, metal and sheet conductance of the three E
    components, per cell the permeability, the pole rows of the cells or, where averaged, of each component, and
    the share of each E component that the conductor occupancy takes away."""
    permittivity: tuple
    conductivity: tuple
    metal: tuple
    sheet: tuple
    permeability: Any
    cell_poles: Any
    edge_poles: tuple
    held: tuple = (None,) * 3


def solved_line(grid, materials, *, debye=None, lorentz=None, edges=None, sheets=None, pending=None,
                occupancy=None, design_occupancy=None, design_box=None):
    """The values of the field update for ``materials`` with the medium of ``design_box`` in them, the drawn metal
    ``edges``, the run's ``sheets`` and the conductor occupancy of the whole grid and of a design box."""
    from rfx.core.yee import component_e_materials
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.model.materials import electric_cell_sizes
    from rfx.model.occupancy import build_edge_keep
    from rfx.model.overrides import with_region_values
    from rfx.model.volume_medium import smoothed_volume

    periodic = tuple(period is not None for period in grid_nodes(grid)[1])
    held = jax.tree_util.tree_map(jax.lax.stop_gradient, materials)
    with jax.ensure_compile_time_eval():
        inside, edge_loss = None, None
        if design_box is not None:
            box = design_box.bounds
            inside = tuple(slice(box[2 * a], box[2 * a + 1]) for a in range(3))
            region = jax.tree_util.tree_map(jax.lax.stop_gradient, dict(eps_r=design_box.eps_r, sigma=design_box.sigma))
            if isinstance(design_box.sigma, (tuple, list)):
                edge_loss = region.pop("sigma")
            held = with_region_values(held, box, **region)
        eps, sigma = component_e_materials(held, periodic, high_wall=unpadded_high_walls(grid),
                                           cell_sizes=electric_cell_sizes(grid))
        if edge_loss is not None:
            sigma = tuple(jnp.asarray(all_).at[inside].set(own)
                          for all_, own in zip(sigma, edge_loss, strict=True))
        dt = grid.dt if is_tracer(grid.dt) else float(grid.dt)
        medium = smoothed_volume(held, pending=pending, sigma=sigma)
        if medium is not None:
            eps, sigma = medium.eps, medium.sigma
            cell_poles, edge_poles = [], tuple(list(medium.pole_rows(c)) for c in range(3))
        else:
            cell_poles, edge_poles = cell_pole_rows(debye, lorentz, dt), ([], [], [])
        keep = build_edge_keep(None if occupancy is None else jax.lax.stop_gradient(occupancy), periodic=periodic,
                               shape=grid.shape, design=design_occupancy)
    return SolvedLine(eps, sigma, conducting_edges(grid, edges, periodic),
                      (None,) * 3 if sheets is None else sheets.sigma_sheet,
                      held.mu_r, cell_poles, edge_poles, (None,) * 3 if keep is None else tuple(1 - k for k in keep))


def refuse_uneven_span(span, line, standing=()):
    """Compare the plane's chamber including its metal perimeter, so a break in a wall is visible."""
    labels = chambers(line.metal, span.axis, span.last, tuple(p is not None for p in span.periods))
    chamber = labels == labels[span.seed]
    judged, found = [], []
    for c, metal in enumerate(line.metal):
        full = _rows(span, chamber, (c,), True)
        between = c == span.axis
        rows = tuple(r[:-1] if not between and a == span.axis else r for a, r in enumerate(full))
        u, v = sorted(span.reach)
        for name, (cells, component) in standing:
            if c == component and any(at[span.axis] in full[span.axis] and
                                      np.any((full[u] == at[u]) & (full[v] == at[v])) for at in cells):
                found.append(name)
        judged += [("permittivity", _departure(span, rows, line.permittivity[c], blank=metal, between=between)),
                   ("conductivity in S/m", _departure(span, rows, line.conductivity[c], blank=metal,
                                                      floor=_NO_LOSS, between=between)),
                   ("metal", _departure(span, full, metal, between=between))]
        if line.sheet[c] is not None:
            judged.append(("sheet conductivity in S/m",
                           _departure(span, full, line.sheet[c], blank=metal, between=between)))
        if line.edge_poles[c]:
            judged.append(("poles", _departure(span, rows, partial(other_poles, line.edge_poles[c]), blank=metal,
                                               between=between)))
        if line.held[c] is not None:
            judged.append(("conductor occupancy",
                           _departure(span, full, line.held[c], blank=metal, floor=_NO_METAL, between=between)))
    cells = _rows(span, chamber, (0, 1, 2))
    if line.permeability is not None:
        judged.append(("permeability", _departure(span, cells, line.permeability, between=True)))
    if line.cell_poles:
        judged.append(("poles", _departure(span, cells, partial(other_poles, line.cell_poles), between=True)))
    judged = [(name, stats) for name, stats in judged if stats is not None]

    def check(*values):
        worst: dict = {}
        for start, (name, _) in enumerate(judged):
            any_, low, high, value, beside = np.broadcast_arrays(*values[5 * start:5 * start + 5])
            if not np.any(any_):
                continue
            one = np.unravel_index(np.argmax(np.where(any_, np.abs(value - beside), -1)), any_.shape)
            new = (float(low[one]), float(high[one]), float(value[one]), float(beside[one]))
            old = worst.get(name, (np.inf, -np.inf, 0., 0.))
            pair = new[2:] if abs(new[2] - new[3]) > abs(old[2] - old[3]) else old[2:]
            worst[name] = (min(new[0], old[0]), max(new[1], old[1]), *pair)
        named = list(found)
        for name, (low, high, value, beside) in worst.items():
            place = f"{'xyz'[span.axis]} = {low * 1e3:.4g} to {high * 1e3:.4g} mm"
            same = {"metal": "metal that differs from the metal at the plane",
                    "poles": "a dispersive medium that differs from the one at the plane"}
            named.append(f"{same.get(name, f'{name} {value:.4g} against {beside:.4g} just before the plane')}, {place}")
        if named:
            more = "" if len(named) <= 4 else f"; and {len(named) - 4} more"
            raise RfxRefusal(
                f"{span.owner} carries its waves over the line from the port to its plane at "
                f"{'xyz'[span.axis]} = {1e3 * float(span.nodes[span.axis][span.last]):.4g} mm as if that line were "
                f"uniform, and it is not: {'; '.join(named[:4])}{more}. What lies there would be missing from S or "
                f"counted twice. {span.remedy}")

    from rfx.measurement.msl_planes import readable_values
    values = [jax.lax.stop_gradient(v) if is_tracer(v) else v for _, stats in judged for v in stats]
    known = [readable_values(v) for v in values]
    if any(v is None for v in known):
        traced_check("ports with planes down the line", "uniform line up to the planes", check, *values)
    else:
        check(*known)


def _millimetres(position):
    return "(" + ", ".join(f"{1e3 * float(c):.4g}" for c in position) + ") mm"


def standing_parts(sim, grid):
    """Every ``add_lumped_rlc`` and ``add_port`` of the model as ``(name, (cells, component axis))``."""
    from rfx._internal._grid_metric import field_index
    from rfx.model.lumped_stamp import _wire_port_cells
    from rfx.sources.sources import WirePort

    parts = []
    for kind, entries in (("add_lumped_rlc", sim._lumped_rlc), ("add_port", sim._ports)):
        for number, entry in enumerate(entries):
            if getattr(entry, "is_soft_source", False):
                continue
            if getattr(entry, "extent", None) is None:
                cells = [field_index(grid, entry.position, entry.component)]
            else:
                end = [at + entry.extent * (a == "xyz".index(entry.component[1])) for a, at in enumerate(entry.position)]
                cells = _wire_port_cells(grid, WirePort(start=entry.position, end=tuple(end), component=entry.component,
                                                        impedance=entry.impedance, excitation=entry.waveform))
            parts.append((f"{kind} #{number} at {_millimetres(entry.position)}",
                          (cells, "xyz".index(entry.component[1]))))
    return parts


def refuse_uneven_msl_lines(calculator, sim, entries, spans, trace_planes, grid, materials, *, debye=None,
                            lorentz=None, edges=None, sheet_specs=(), eps_override=None):
    """``refuse_uneven_span`` for microstrip ports, from the feed to the first probe, which S is read on.

    ``trace_planes`` holds the lowest and highest metal node of each trace.
    """
    from rfx.model.conductors import SheetConductors
    from rfx.model.overrides import apply_material_overrides
    from rfx.sources.msl_port import msl_axis_roles

    materials = apply_material_overrides(materials, eps_override=eps_override)
    with jax.ensure_compile_time_eval():
        sheets = SheetConductors(tuple(sheet_specs), sim._periodic_flags()).sheet_context(edges)
    line = solved_line(grid, materials, debye=debye, lorentz=lorentz, edges=edges, sheets=sheets)
    standing = standing_parts(sim, grid)
    feeds = []
    for port, at in zip(entries, spans, strict=True):
        *axes, sign = msl_axis_roles(port.direction)
        along, across, normal = ("xyz".index(name) for name in axes)
        cells = [tuple({along: at["i_feed"], across: j, normal: k}[a] for a in range(3))
                 for j in range(at["j_lo"], at["j_hi"] + 1) for k in range(at["k_lo"], at["k_hi"])]
        feeds.append((along, across, normal, int(sign), (f"the feed of the microstrip port {port.name!r}",
                                                         (cells, normal))))
    for number, (port, at, (low, high)) in enumerate(zip(entries, spans, trace_planes, strict=True)):
        along, across, normal, sign, _ = feeds[number]
        span = port_span(
            owner=f"{calculator}: the microstrip port {port.name!r}",
            remedy="Move the port or the part so that the line from the feed to the first probe is uniform. "
                   "n_probe_offset sets the first probe; it should stand five board heights from the feed.",
            axis=along, feed=at["i_feed"], last=at["i_feed"] + sign * int(port.n_probe_offset),
            conductor={across: (at["j_lo"], at["j_hi"]), normal: (int(low), int(high))}, ground=(normal, at["k_lo"]),
            grid=grid, middle=at["j_substrate"])
        others = [feed[-1] for other, feed in enumerate(feeds) if other != number]
        refuse_uneven_span(span, line, standing + others)


def refuse_uneven_wire_line(sim, port, specs, grid, materials, *, cells, debye=None, lorentz=None, edges=None,
                            sheets=None, pending=None, occupancy=None, design_occupancy=None, design_box=None):
    """``refuse_uneven_span`` for a wire port with reference planes, from the port to the farther plane."""
    far = specs[-1]
    own = "xyz".index(port.component[1])
    span = port_span(
        owner=f"reference_plane_cells: the wire port at {_millimetres(port.position)}",
        remedy="Move the port or the part so that the line from the port to twice reference_plane_cells is uniform.",
        axis=far.line_axis, feed=int(cells[0][far.line_axis]), last=far.plane_index,
        conductor={far.u_axis: (far.u_lo_leg + 1, far.u_hi_leg), far.v_axis: (far.v_lo_leg + 1, far.v_hi_leg)},
        ground=(far.comp_axis, far.e_lo if far.current_sign > 0 else far.e_hi), grid=grid,
        middle=far.third_index)
    home = {tuple(int(n) for n in cell) for cell in cells}
    standing = [(name, (at, component)) for name, (at, component) in standing_parts(sim, grid)
                if component != own or not home & {tuple(int(n) for n in cell) for cell in at}]
    refuse_uneven_span(
        span, solved_line(grid, materials, debye=debye, lorentz=lorentz, edges=edges, sheets=sheets,
                          pending=pending, occupancy=occupancy, design_occupancy=design_occupancy,
                          design_box=design_box), standing)
