"""Tell the user when current runs along an edge of a resistive film that the cells do not resolve."""
from __future__ import annotations

from rfx.core.jax_utils import is_tracer
from rfx.grid import C0
from rfx.preflight._common import PreflightWarning, _fmt_len
from rfx.preflight._not_judged import not_judged
from rfx.preflight._subjects import finding_subjects

CODE = "film_edge_current"
MAX_LISTED = 5
FEWEST_OHMS, MOST_OHMS = 40.0, 800.0
"""Sheet resistances with about 10 % excess loss, times the wavelength over the cell across the edge."""
BAND = 10.0
"""A frequency below ``freq_max`` over this is not looked at."""


def film_edge_band(ohms, cell):
    """The frequencies in Hz between which the loss of a film with this cell across its edge reads 10 % high or more."""
    return ohms * C0 / (MOST_OHMS * cell), ohms * C0 / (FEWEST_OHMS * cell)


def _edge_cells(ctx, sheet, axis):
    """The mean of the two cells beside each free edge of the film across ``axis``."""
    span = sheet.solved_spans[axis]
    widths = [float(w) for w in ctx.grid.cells(axis)]
    return [(widths[(node - 1) % len(widths)] + widths[node % len(widths)]) / 2
            for node, free in ((span.i0, span.free_lo), (span.i1, span.free_hi)) if free]


def _shorted(ctx, sheet):
    """Whether the film lies on a perfectly conducting wall of the domain, where it has no effect."""
    ends = {0: "_lo", ctx.grid.shape[sheet.normal_axis] - 1: "_hi"}
    side = ends.get(int(sheet.plane))
    return side is not None and "xyz"[sheet.normal_axis] + side in ctx.sim._boundary_spec.pec_faces()


def warn_film_edge_current(_w, ctx):
    """Report Box films whose loss comes out too high because current crowds at a free edge.

    Next to an edge that it runs along, the current density of a thin film rises over a distance of about
    ``R / (omega * mu0)``. Cells wider than that spread it over half a cell of conductor, and the film loses too much.
    The range of sheet resistance and frequency is that of a film between two metal ends in an Ez mode of a closed box,
    solved with 8 to 48 cells across the film and compared with the mode calculated without a mesh. The film was a
    third of a wavelength wide; one wider than half a wavelength or close to a metal plane loses less too much. A film
    that metal joins in part of an end can have current along any of its free edges, so the ranges of all of them are
    given as one.
    """
    from rfx.model.film_edges import _is_film, film_sheets
    sim = ctx.sim
    films = [tc for tc in sim._thin_conductors if _is_film(tc)]
    if not films or getattr(sim, "_mode", "3d") == "2d_tez":
        return
    if is_tracer(sim._freq_max) or any(is_tracer(v) for tc in films for v in (tc.sigma_bulk, tc.thickness)):
        not_judged(None, "warn_film_edge_current")
        return
    top = float(sim._freq_max)
    rows = []
    for film in film_sheets(ctx):
        cells = [cell for a in range(3) if film.along[a] for cell in _edge_cells(ctx, film.sheet, a)]
        if not cells or _shorted(ctx, film.sheet):
            continue
        low, high = film_edge_band(film.ohms, max(cells))[0], film_edge_band(film.ohms, min(cells))[1]
        if low < top and high > top / BAND:
            rows.append((film.entry, film.ohms, cells, max(low, top / BAND), min(high, top)))
    if not rows:
        return
    listed = "; ".join(
        f"thin_conductor[{i}] ({ohms:.4g} ohm per square, "
        + " to ".join(dict.fromkeys(_fmt_len(cell) for cell in (min(cells), max(cells))))
        + f" cells at its free edges) from {low / 1e9:.3g} to {high / 1e9:.3g} GHz, about 10 % or less at "
        f"{top / 1e9:.3g} GHz with cells of {_fmt_len(ohms * C0 / (MOST_OHMS * top))}"
        for i, ohms, cells, low, high in rows[:MAX_LISTED])
    more = f"; and {len(rows) - MAX_LISTED} more" if len(rows) > MAX_LISTED else ""
    _w.warn(PreflightWarning(
        f"{len(rows)} resistive film(s) can carry current along a free edge, where it crowds into less than a cell. "
        "Their loss then comes out too high, by up to about 30 %, and by less where the film is wider than about half "
        f"a wavelength or wide against its height over a metal plane: {listed}{more}. A first refinement can raise the "
        "loss, so two meshes that agree do not show that it is right, and `edge_aware_profiles` does not reduce it. "
        "Cells higher than wide beside the film make it worse.",
        code=CODE, severity="warning", source="warn_film_edge_current",
        **finding_subjects(ctx, objects=tuple(("_thin_conductors", row[0]) for row in rows))))
