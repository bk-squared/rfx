"""Tell the user when the mesh joins two flat conductors across a gap that is drawn between them."""
from __future__ import annotations

import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Box
from rfx.materials.thin_conductor import sheet_bounds
from rfx.preflight._common import PreflightWarning, _fmt_len
from rfx.preflight._not_judged import not_judged
from rfx.preflight._subjects import finding_subjects

CODE = "conductor_gap_joined"
SOURCE = "warn_conductor_gap_joined"
MAX_LISTED = 5
SAMPLES = 16
"""Points per cell on which the drawing is read: a gap below about a tenth of a cell is not seen, nor is a film
narrower than one of these steps, which is then left alone."""
AROUND = 2
"""Films that the drawing joins within this many cells of the place are joined there."""


def _drawing(shape):
    """A shape with the corners of its bounding box, or None where it has none: its outline is then not read."""
    lo, hi = sheet_bounds(shape)
    return None if lo is None or hi is None else (shape, (lo, hi))


def _plane(drawing, normal, height, lines, periods):
    """Where the plane at ``height`` holds the drawn body, on the points of two in-plane lines.

    A body that ends at the plane is read a sixteenth of a step of the points inside it. A shape of the user's own
    that cannot be read on these points is left out."""
    shape, (lo, hi) = drawing
    if not lo[normal] - 1e-9 * abs(height) <= height <= hi[normal] + 1e-9 * abs(height):
        return np.zeros(tuple(map(len, lines)), dtype=bool)
    across = [a for a in range(3) if a != normal]
    held = np.zeros(tuple(map(len, lines)), dtype=bool)
    turns = [(0.,) if period is None else period * np.arange(
        np.floor((lo[a] - line[-1]) / period), np.ceil((hi[a] - line[0]) / period) + 1)
        for a, line, period in zip(across, lines, periods)]
    for first in turns[0]:
        for second in turns[1]:
            u, v = lines[0] + first, lines[1] + second
            if u[-1] < lo[across[0]] or u[0] > hi[across[0]] or v[-1] < lo[across[1]] or v[0] > hi[across[1]]:
                continue
            if type(shape) is Box:
                held |= np.logical_and.outer(*(
                    (line >= lo[a] - 1e-6 * (line[1] - line[0])) & (line <= hi[a] + 1e-6 * (line[1] - line[0]))
                    for line, a in zip((u, v), across)))
                continue
            points, step = [u, v], u[1] - u[0]
            inside = min(step / SAMPLES, (hi[normal] - lo[normal]) / 2)
            at = min(max(height, lo[normal] + inside), hi[normal] - inside)
            points.insert(normal, at + step * np.arange(-1, 2))
            try:
                held |= np.asarray(shape.mask_on_coords(*points), dtype=bool).take(1, axis=normal)
            except (IndexError, TypeError, ValueError):
                continue
    return held


def _connected(drawn, start, end):
    """Whether the drawn points next to ``start`` and next to ``end`` belong to one piece of the drawing.

    A drawing too narrow for the points shows none of them, and is taken as one piece."""
    places = np.argwhere(drawn)
    if not len(places):
        return True
    begin, last = (tuple(places[np.argmin(((places - np.asarray(at)) ** 2).sum(axis=1))]) for at in (start, end))
    reached = np.zeros(tuple(n + 2 for n in drawn.shape), dtype=bool)
    reached[begin[0] + 1, begin[1] + 1] = True
    inside = np.pad(drawn, 1)
    while True:
        grown = reached.copy()
        for axis in (0, 1):
            grown = grown | np.roll(grown, 1, axis) | np.roll(grown, -1, axis)
        grown &= inside
        if grown[last[0] + 1, last[1] + 1]:
            return True
        if (grown == reached).all():
            return False
        reached = grown


def _joined_cells(held, periodic):
    """Pairs of cells of a film plane that touch while no film holds both: neighbours, and corners nobody fills."""
    union = held.any(axis=0)
    for step in ((1, 0), (0, 1), (1, 1), (1, -1)):
        def moved(cells, by):
            out = np.roll(cells, tuple(-n for n in by), axis=(-2, -1))
            for axis, n in zip((-2, -1), by):
                if n and not periodic[axis]:
                    np.moveaxis(out, axis, 0)[-1 if n > 0 else 0] = False
            return out
        pairs = union & moved(union, step) & ~(held & moved(held, step)).any(axis=0)
        if all(step):
            pairs &= ~moved(union, (step[0], 0)) & ~moved(union, (0, step[1]))
        for i, j in np.argwhere(pairs).tolist():
            other = (i + step[0]) % union.shape[0], (j + step[1]) % union.shape[1]
            yield (i, j), step, (int(held[:, i, j].argmax()), int(held[(slice(None), *other)].argmax()))


def _film_planes(sim, ctx):
    from rfx.model.film_geometry import prepare_film_footprints
    from rfx.model.thin_conductors import dc_film_plane
    footprints = prepare_film_footprints(sim._thin_conductors, ctx.grid)
    planes: dict = {}
    for index, film in footprints.items():
        drawing = _drawing(sim._thin_conductors[index].shape)
        if drawing is None:
            continue
        shape, (lo, hi) = drawing
        normal, _ = dc_film_plane(shape, ctx.grid)
        mask = np.asarray(film.mask, dtype=bool)
        if not mask.any():
            continue
        planes.setdefault((normal, int(np.argwhere(mask.any(axis=tuple(a for a in range(3) if a != normal)))[0, 0])),
                          []).append((index, mask.any(axis=normal), (lo[normal] + hi[normal]) / 2))
    return planes


def joined_gaps(sim, ctx):
    """The gaps of the drawing across which cells of two films touch: ``{(film, film): (axes, place)}`` of the first."""
    sheets = [_drawing(tc.shape) for tc in sim._thin_conductors]
    metal = [drawing for drawing in (_drawing(e.shape) for e in ctx.interior_pec_entries()) if drawing is not None]
    grid, found = ctx.grid, {}
    for (normal, _), films in _film_planes(sim, ctx).items():
        across = [a for a in range(3) if a != normal]
        periodic = ["xyz"[a] in (getattr(grid, "periodic_axes", "") or "") for a in across]
        nodes = [np.asarray(ctx.nodes[a], dtype=float)[:grid.shape[a]] for a in across]
        widths = [np.asarray(grid.cells(a), dtype=float) for a in across]
        periods = [float(sim._domain[a]) if p else None for a, p in zip(across, periodic)]
        own = {index: height for index, _, height in films}
        heights = sorted(set(own.values()))
        read = [(drawing, (own[i],) if i in own else heights)
                for i, drawing in enumerate(sheets) if drawing is not None]
        read += [(drawing, heights) for drawing in metal]
        for cell, step, pair in _joined_cells(np.stack([mask for _, mask, _ in films]), periodic):
            pair = tuple(sorted(films[n][0] for n in pair))
            if pair in found:
                continue
            lines, ends = [], []
            for t in (0, 1):
                n, first = grid.shape[across[t]], min(cell[t], cell[t] + step[t])
                here = np.arange(first - AROUND, first + abs(step[t]) + AROUND + 1)
                if not periodic[t]:
                    here = here[(here >= 0) & (here < n)]
                start = nodes[t][here % n] + (here // n) * (periods[t] or 0.)
                parts = (np.arange(SAMPLES) + .5) / SAMPLES * widths[t][here % n][:, None]
                lines.append((start[:, None] + parts).ravel())
                ends.append([SAMPLES * (at - here[0]) + (SAMPLES - 1) / 2 for at in (cell[t], cell[t] + step[t])])
            drawn = np.any([_plane(d, normal, h, lines, periods) for d, at in read for h in at], axis=0)
            if not _connected(drawn, *zip(*ends)):
                at = [np.interp(np.mean(end), np.arange(len(line)), line) for end, line in zip(ends, lines)]
                found[pair] = across, [float(x % period if period else x) for x, period in zip(at, periods)]
    return found


def warn_conductor_gap_joined(_w, ctx) -> None:
    """Report resistive films whose cells touch across a gap of the drawing."""
    sim = ctx.sim
    films = [tc for tc in sim._thin_conductors if not tc.is_pec and tc.surface_impedance_f0 is None]
    if len(films) < 2:
        return
    drawn = [drawing for drawing in (_drawing(tc.shape) for tc in sim._thin_conductors) if drawing is not None]
    if any(is_tracer(v) for _, corners in drawn for corner in corners for v in corner) \
            or any(is_tracer(ctx.grid.cells(a)) for a in range(3)):
        not_judged(None, SOURCE)
        return
    found = joined_gaps(sim, ctx)
    if not found:
        return
    listed = "; ".join(
        f"thin_conductor[{one}] and thin_conductor[{two}] near "
        + ", ".join(f"{'xyz'[a]} = {_fmt_len(at)}" for a, at in zip(axes, place))
        for (one, two), (axes, place) in list(found.items())[:MAX_LISTED])
    more = f"; and {len(found) - MAX_LISTED} more pairs" if len(found) > MAX_LISTED else ""
    _w.warn(PreflightWarning(
        f"The cells of {len(found)} pair(s) of resistive films touch where the drawing has a gap between them: {listed}"
        f"{more}. Current then crosses that gap on this mesh. Use smaller cells, or draw the films two cells apart "
        "there, also from corner to corner.",
        code=CODE, severity="warning", source=SOURCE,
        **finding_subjects(ctx, objects=tuple(("_thin_conductors", n) for n in sorted({n for p in found for n in p})))))
