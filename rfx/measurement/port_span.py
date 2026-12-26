"""What lies between a port and the last plane its waves are carried over.

A port that reads its waves on planes some way down the line carries them back over a line it takes to be uniform.
This compares every realized cross-section of that stretch with the one beside the port.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxRefusal

FIELD_REACH = 2.0
_SAME = 1e-6


class PortSpan(NamedTuple):
    """The cells ``[lo, hi)`` on each axis that hold the line's field between the port and its last plane.

    ``feed`` and ``last`` are the E nodes of the port and of that plane on ``axis``; ``nodes`` holds the node
    coordinates of the three axes.
    """
    owner: str
    remedy: str
    axis: int
    feed: int
    last: int
    window: tuple
    nodes: tuple


def port_span(*, owner, remedy, axis, feed, last, line, gap, nodes):
    """Span of a line whose conductor and gap lie between the nodes ``line[a] = (lo, hi)`` on both other axes.

    The field is followed ``FIELD_REACH`` gap heights beyond the conductor, and not beyond its return, which is the
    lower end of the axis in ``line["return"]``.
    """
    window = [(min(feed, last), max(feed, last))] * 3
    for other in {0, 1, 2} - {axis}:
        at, (lo, hi) = np.asarray(nodes[other], float), line[other]
        reach = FIELD_REACH * gap * (1 + 1e-9)
        below = lo if other == line["return"] else int(np.searchsorted(at, at[lo] - reach))
        window[other] = (below, min(int(np.searchsorted(at, at[hi] + reach, side="right")) - 1, len(at) - 1))
    return PortSpan(owner, remedy, axis, int(feed), int(last), tuple(window), tuple(nodes))


def _sections(span, values, *, on_nodes=False):
    """The window of ``values``, the section beside the port first."""
    index = [slice(lo, max(hi, lo + 1)) for lo, hi in span.window]
    lo, hi = span.window[span.axis]
    index[span.axis] = slice(lo + 1, hi + 1) if on_nodes and span.last > span.feed else slice(lo, hi)
    part = values[tuple(index)]
    part = part if is_tracer(part) else np.asarray(part)
    xp = jnp if is_tracer(part) else np
    part = xp.moveaxis(part, span.axis, 0)
    return part[::-1] if span.last < span.feed else part


def _departure(span, values, *, on_nodes=False):
    """Number of departing sections, the nearest and farthest of them, and the two values where they differ most."""
    part = _sections(span, values, on_nodes=on_nodes)
    xp = jnp if is_tracer(part) else np
    part = part.astype(float) if part.dtype == bool else part
    apart = xp.abs(part - part[:1])
    differs = apart > _SAME * xp.maximum(xp.abs(part), xp.abs(part[:1]))
    here = differs.any(axis=(1, 2))
    order = xp.arange(part.shape[0])
    worst = xp.argmax(xp.where(differs, apart, 0).reshape(-1))
    return (here.sum(), xp.where(here, order, part.shape[0]).min(), xp.where(here, order, -1).max(),
            part.reshape(-1)[worst], xp.broadcast_to(part[:1], part.shape).reshape(-1)[worst])


def _place(span, first, last):
    """The stretch covered by sections ``first`` to ``last``, counted from the port, in mm."""
    step = 1 if span.last > span.feed else -1
    ends = sorted(float(span.nodes[span.axis][span.feed + step * int(n)]) for n in (first, last + 1))
    return f"{'xyz'[span.axis]} = {ends[0] * 1e3:.4g} to {ends[1] * 1e3:.4g} mm"


def _quantities(materials, debye, lorentz):
    from rfx.materials.relative_strength import RelativeStrength

    named = [("permittivity", materials.eps_r), ("permeability", materials.mu_r),
             ("conductivity in S/m", materials.sigma)]
    for kind, spec in (("Debye", debye), ("Lorentz or Drude", lorentz)):
        for pole, mask in zip(*spec) if spec is not None else ():
            strength = pole.delta_eps if kind == "Debye" else pole.kappa
            strength = strength.value if isinstance(strength, RelativeStrength) else strength
            if mask is not None or jnp.ndim(strength):
                named.append((f"strength of a {kind} pole", strength if mask is None else mask * strength))
    return named


def elements_in_span(span, grid, elements):
    """``add_lumped_rlc`` entries that stand across or along the line beyond the port, up to its last plane."""
    from rfx._internal._grid_metric import field_index

    found = []
    for number, element in enumerate(elements):
        cell = field_index(grid, element.position, element.component)
        along = "xyz".index(element.component[1])
        ends = [(lo, hi) for lo, hi in span.window]
        lo, hi = ends[span.axis]
        if along != span.axis:
            lo, hi = (lo + 1, hi + 1) if span.last > span.feed else (lo, hi)
        ends[span.axis] = (lo, hi)
        inside = [low <= at < high + (axis not in (span.axis, along)) for axis, (at, (low, high))
                  in enumerate(zip(cell, ends))]
        if all(inside):
            found.append((number, element))
    return found


def refuse_uneven_span(span, grid, materials, *, debye=None, lorentz=None, conductors=(), edges=None, elements=()):
    """Refuse a request whose line is not the same from the port to its last plane, naming what lies there and where.

    ``conductors`` are cell masks, ``edges`` the realized conductor edges of the three field components. Values
    traced by an eager transform are read; under ``jax.jit`` the comparison runs as a host callback of the compiled
    call.
    """
    found = []
    for number, element in elements_in_span(span, grid, elements):
        at = ", ".join(f"{1e3 * float(c):.4g}" for c in element.position)
        found.append(f"add_lumped_rlc #{number} at ({at}) mm")
    judged = [(name, _departure(span, values)) for name, values in _quantities(materials, debye, lorentz)]
    judged += [("metal", _departure(span, mask)) for mask in conductors if mask is not None]
    for component, mask in enumerate(edges or ()):
        judged.append(("metal", _departure(span, mask, on_nodes=component != span.axis)))

    def check(*values):
        named = list(found)
        for start, (name, _) in enumerate(judged):
            count, first, last, value, beside = np.broadcast_arrays(*values[5 * start:5 * start + 5])
            if not np.any(count):
                continue
            one = np.unravel_index(np.argmax(count), count.shape)
            place = _place(span, first[one], last[one])
            text = (f"metal that is not the same as beside the port, {place}" if name == "metal"
                    else f"{name} {float(value[one]):.4g} against {float(beside[one]):.4g} beside the port, {place}")
            if text not in named:
                named.append(text)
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


def refuse_uneven_msl_lines(calculator, entries, spans, grid, materials, *, debye=None, lorentz=None, edges=None,
                            elements=(), eps_override=None):
    """``refuse_uneven_span`` for microstrip ports, from the feed to the first probe, which S is read on."""
    from rfx.sources.msl_port import _msl_grid_geometry, msl_axis_roles

    nodes, _ = _msl_grid_geometry(grid)
    if eps_override is not None:
        materials = materials._replace(eps_r=jnp.asarray(eps_override))
    for port, at in zip(entries, spans, strict=True):
        *axes, sign = msl_axis_roles(port.direction)
        along, across, normal = ("xyz".index(name) for name in axes)
        low, high = at["k_lo"], at["k_hi"]
        span = port_span(
            owner=f"{calculator}: the microstrip port {port.name!r}",
            remedy="Move the port or the part, or set n_probe_offset so that the first probe stands before it.",
            axis=along, feed=at["i_feed"], last=at["i_feed"] + int(sign) * int(port.n_probe_offset),
            line={across: (at["j_lo"], at["j_hi"]), normal: (low, high), "return": normal},
            gap=float(nodes[normal][high] - nodes[normal][low]), nodes=nodes)
        refuse_uneven_span(span, grid, materials, debye=debye, lorentz=lorentz, edges=edges, elements=elements)


def refuse_uneven_wire_line(port, specs, grid, materials, *, cells, debye=None, lorentz=None, conductor=None,
                            edges=None, elements=()):
    """``refuse_uneven_span`` for a wire port with reference planes, from the port to the farther plane."""
    from rfx.sources.msl_port import _msl_grid_geometry

    nodes, _ = _msl_grid_geometry(grid)
    far, axis = specs[-1], specs[-1].line_axis
    line = {far.u_axis: (far.u_lo_leg + 1, far.u_hi_leg), far.v_axis: (far.v_lo_leg + 1, far.v_hi_leg)}
    gap_axis, on_gap = far.comp_axis, [cell[far.comp_axis] for cell in cells]
    low, high = min(on_gap), max(on_gap) + 1
    line[gap_axis] = (min(low, line[gap_axis][0]), max(high, line[gap_axis][1]))
    line["return"] = gap_axis
    span = port_span(
        owner=f"reference_plane_cells: the wire port at {tuple(port.position)}",
        remedy="Reduce reference_plane_cells so that both planes stand before it, or move the port.",
        axis=axis, feed=int(cells[0][axis]), last=far.plane_index, line=line,
        gap=float(nodes[gap_axis][high] - nodes[gap_axis][low]), nodes=nodes)
    refuse_uneven_span(span, grid, materials, debye=debye, lorentz=lorentz, conductors=(conductor,), edges=edges,
                       elements=elements)
