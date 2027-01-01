"""Restrict geometric comparisons to the physical interior of the grid."""
from dataclasses import replace


def interior_rows(rows, record):
    """An absorber continuation has no independently drawn end.

    A period is compared as a period only where it is the drawn domain. An axis that a plane wave wraps
    together with its pads is compared inside the domain, like an absorbing one.
    """
    from rfx.model.realization_table import _axis

    result = []
    for row in rows:
        if row.family not in ("material", "volume", "sheet", "lossy", "wire"):
            result.append(row)
            continue
        axes, clipped, continued = [], [], set(row.continued_faces)
        for axis in row.axes:
            a = "xyz".index(axis.axis)
            domain = record.domain[a]
            low = domain.padding[0]
            walls = (float(record.nodes[a][low]),
                     float(record.nodes[a][low + domain.n_cells]))
            declared = axis.declared_bounds_m
            if declared is None:
                axes.append(axis)
                continue
            if record.periodic[a] and not any(domain.padding):
                period = walls[1] - walls[0]
                drawn = wrapped_intervals(declared, walls[0], period)
                source = row.record_axes[a] if row.record_axes else None
                on_plane = row.plane is not None and row.plane[0] == a
                realized = (() if on_plane else getattr(source, "occupied_intervals_m", ())) or wrapped_intervals(
                    axis.bounds_m, walls[0], period)
                ds = sum(hi-lo for lo, hi in drawn)
                rs = sum(hi-lo for lo, hi in realized)
                whole = declared[1] - declared[0] >= period * (1 - 1e-9)
                compared = (drawn[0] if whole else declared) if source is None else free_end_bounds(
                    source, drawn[0] if whole else declared, axis.bounds_m)
                axes.append(replace(axis, declared_span_m=ds, realized_span_m=rs,
                    declared_bounds_m=(drawn[0][0], drawn[-1][1]),
                    bounds_m=(realized[0][0], realized[-1][1]),
                    miss_cells=(rs-ds)/axis.cell_size_m,
                    miss_percent=100*(rs-ds)/ds if ds else None,
                    centroid_shift_cells=centroid_shift(realized, compared, period)/axis.cell_size_m,
                    declared_intervals_m=drawn, realized_intervals_m=realized))
                continue
            drawn, realized = list(declared), list(axis.bounds_m)
            for side, wall in enumerate(walls):
                outside = drawn[side] < wall if side == 0 else drawn[side] > wall
                if outside:
                    face = axis.axis + ("-" if side == 0 else "+")
                    clipped.append((face, drawn[side], wall))
                    drawn[side] = wall
                    if domain.padding[side]:
                        continued.add(axis.axis + ("-lo" if side == 0 else "-hi"))
                        realized[side] = wall
                realized[side] = min(max(realized[side], walls[0]), walls[1])
            compared = free_end_bounds(row.record_axes[a] if row.record_axes else None, drawn, realized)
            axes.append(axis if tuple(drawn) == declared == compared and tuple(realized) == axis.bounds_m else
                        _axis(axis.axis, tuple(drawn), tuple(realized), axis.cell_size_m, compared))
        result.append(replace(row, axes=tuple(axes), clipped_faces=tuple(clipped),
                              continued_faces=tuple(face for axis in "xyz" for side in ("lo", "hi")
                                                    if (face := axis + "-" + side) in continued)))
    return tuple(result)


def free_end_bounds(source, drawn, realized):
    """The drawn bounds, with the solved coordinate at an end that is joined to other metal or to a wall.

    A joined end is no edge of the conductor, so its place carries no shift of the sheet.
    """
    free = getattr(source, "free_ends", None)
    if free is None:
        return tuple(drawn)
    return tuple(float(d if end else r) for d, r, end in zip(drawn, realized, free))


def centroid_shift(intervals, drawn, period):
    """How far the middle of ``intervals`` lies from the middle of ``drawn``, the short way around the period.

    The one cell of a 2-D run has no length, so a body has no place along it to miss. A sheet has no
    thickness, so along its normal its plane is its middle.
    """
    if not period > 0:
        return 0.
    middle, moment, span = 0.5 * (drawn[0] + drawn[1]), 0., 0.
    for lo, hi in intervals:
        start = (lo - middle + 0.5 * period) % period - 0.5 * period
        for a, b in ((start, min(start + hi - lo, 0.5 * period)), (-0.5 * period, start + hi - lo - period)):
            if b > a:
                moment, span = moment + 0.5 * (b * b - a * a), span + b - a
    if span:
        return moment / span
    plane = 0.5 * (intervals[0][0] + intervals[-1][1])
    return (plane - middle + 0.5 * period) % period - 0.5 * period


def wrapped_intervals(bounds, origin, period):
    """The union of translated intervals inside one fundamental period."""
    lo, hi = bounds
    if hi-lo >= period:
        return ((origin, origin+period),)
    start = origin + (lo-origin) % period
    end = start + hi-lo
    if end <= origin+period:
        return ((start, end),)
    return ((origin, end-period), (start, origin+period))
