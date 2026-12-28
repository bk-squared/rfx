"""Tell the user when the staircased edge of a resistive film adds loss."""

import math

import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import EPS_0, MU_0
from rfx.geometry.csg import Box
from rfx.grid import C0
from rfx.model.volume_medium import magnetic_volumes
from rfx.materials.thin_conductor import sheet_bounds
from rfx.preflight._common import _fmt_len, PreflightWarning
from rfx.preflight._not_judged import not_judged
from rfx.preflight._subjects import finding_subjects

CODE = "film_edge_loss"
MAX_LISTED = 5
TOLERANCE = 0.10
CHARGE = (0.1, 0.2, 0.39, 1.0, 4.2, 39.0)
EXCESS_TIMES_CELLS = (3.8, 3.3, 2.4, 0.85, 0.35, 0.0)
FEWEST_CELLS = 6
LARGEST_CIRCUMFERENCE = 0.5
OUTLINE_SAMPLES = 128
ROUNDEST_REFUSED = 0.7
STAIRCASE = 1.10


def drawn_outline(shape, normal, bounds):
    """Area, outline length, length of its steps and pieces minus holes of a drawn film.

    The drawing is sampled on its own square raster, so the numbers do not
    depend on the mesh. The length averages the crossings of lines in four
    directions, which is within 6 % for any direction of the outline.
    """
    lo, hi = bounds
    tangents = [a for a in range(3) if a != normal]
    step = max(hi[a] - lo[a] for a in tangents) / OUTLINE_SAMPLES
    axes = [np.asarray([0.5 * (lo[normal] + hi[normal])])] * 3
    for a in tangents:
        count = int(math.ceil((hi[a] - lo[a]) / step - 1e-9))
        axes[a] = lo[a] + step * (np.arange(-1, count + 1) + 0.5)
    drawn = np.asarray(shape.mask_on_coords(*axes)).any(axis=normal).astype(int)
    here, right, up, corner = drawn[:-1, :-1], drawn[1:, :-1], drawn[:-1, 1:], drawn[1:, 1:]
    along = np.count_nonzero(here != right) + np.count_nonzero(here != up)
    across = np.count_nonzero(here != corner) + np.count_nonzero(right != up)
    filled = here + right + up + corner
    crossed = np.count_nonzero((filled == 2) & (here == corner))
    single, triple = np.count_nonzero(filled == 1), np.count_nonzero(filled == 3)
    return (float(drawn.sum()) * step**2,
            math.pi / 8 * step * (along + across / math.sqrt(2)),
            step * along,
            (single - triple + 2 * crossed) // 4)


def solved_outline(footprint, widths):
    """Length of the outline the cells build, and the mean cell across it."""
    length = total = 0.0
    for faces, across, along in ((footprint, *widths), (footprint.T, *widths[::-1])):
        steps = (faces[1:] != faces[:-1]) * along[None, :]
        length += float(steps.sum())
        total += float((steps * (0.5 * (across[1:] + across[:-1]))[:, None]).sum())
    return length, total / length if length else None


def corner_nodes(footprint):
    """Nodes on the cells of a footprint, and those of them on its outline."""
    padded = np.pad(footprint, 1).astype(int)
    count = padded[1:, 1:] + padded[:-1, 1:] + padded[1:, :-1] + padded[:-1, :-1]
    count = count[:footprint.shape[0], :footprint.shape[1]]
    return count > 0, (count > 0) & (count < 4)


def layer_of(array, normal, plane):
    return array[(slice(None),) * normal + (plane,)]


def metal_nodes(root, normal, plane):
    """Nodes of one plane that a PEC or a surface-impedance sheet holds."""
    nodes = np.zeros(tuple(np.delete(root.grid.shape, normal)), dtype=bool)
    if root.pec_edges is not None:
        for row, component in enumerate(a for a in range(3) if a != normal):
            edges = np.asarray(layer_of(root.pec_edges[component], normal, plane), dtype=bool)
            nodes |= edges
            np.moveaxis(nodes, row, 0)[1:] |= np.moveaxis(edges, row, 0)[:-1]
    for spec in root.sheet_impedance:
        nodes |= np.asarray(layer_of(spec.mask, normal, plane), dtype=bool)
    return nodes


def crossing_nodes(faces, other, place, shape):
    """Nodes of one plane that a film in a plane across it holds."""
    (across, row), (normal, plane) = other, place
    held = np.zeros(shape, dtype=bool)
    nodes = corner_nodes(faces)[0]
    line = np.take(nodes, plane, axis=[a for a in range(3) if a != across].index(normal))
    np.moveaxis(held, [a for a in range(3) if a != normal].index(across), 0)[row] = line
    return held


def excess_loss(charge, cells):
    """Excess of the solved over the true loss of a compact film with a free edge."""
    return float(np.interp(math.log(charge), np.log(CHARGE), EXCESS_TIMES_CELLS)) / cells


def _judge(shape, conductor, sim, ctx, root, place, footprint, neighbours):
    normal, plane = place
    tangents = [a for a in range(3) if a != normal]
    lo, hi = sheet_bounds(shape)
    area, length, steps, pieces = drawn_outline(shape, normal, (lo, hi))
    widths = [np.asarray(ctx.grid.cells(a), dtype=float)[:n]
              for a, n in zip(tangents, footprint.shape)]
    built, cell = solved_outline(footprint, widths)
    sheet = float(conductor.sigma_bulk) * float(conductor.thickness)
    if (not length or cell is None or sheet <= 0 or min(built, steps) < STAIRCASE * length
            or lo[normal] <= 0 or hi[normal] >= float(sim._domain[normal])):
        return None
    held = metal_nodes(root, normal, plane)
    for faces, other in neighbours:
        held |= corner_nodes(faces)[0] if other == place else crossing_nodes(faces, other, place, held.shape)
    nodes, rim = corner_nodes(footprint)
    size, resistance = 2 * area / length, 1 / sheet
    cells = size / cell
    most = EXCESS_TIMES_CELLS[0] / cells
    if np.all(held[rim]) or most < TOLERANCE:
        return None
    planes = max(plane - 1, 0), min(plane, root.grid.shape[normal] - 1)
    eps, *mu = (np.concatenate([np.asarray(layer_of(values, normal, k))[footprint] for k in planes])
                for values in (root.materials.eps_r, *magnetic_volumes(root.materials)))
    eps = float(np.max(eps))
    small_up_to = LARGEST_CIRCUMFERENCE * C0 / (2 * math.pi * size * math.sqrt(max(eps, 1.0)))
    frequency = min(float(sim._freq_max), small_up_to)
    omega = 2 * math.pi * frequency
    reach = resistance / (omega * MU_0)
    if pieces != 1 or 4 * math.pi * area / length**2 < ROUNDEST_REFUSED:
        reason = "its outline is far from round (a hole, several pieces, a narrow part or sharp corners)"
    elif np.any(held[nodes]) or any(
            lo[a] <= cell / 2 or hi[a] >= float(sim._domain[a]) - cell / 2 for a in tangents):
        reason = "it touches a conductor, another film or the edge of the domain"
    elif any(np.any(m != 1) for m in mu):
        reason = "a magnetic material lies against it"
    elif cells < FEWEST_CELLS:
        reason = (f"only {cells:.1f} cells of {_fmt_len(cell)} cover {_fmt_len(size)} (twice its area over "
                  f"its outline); the estimate needs {FEWEST_CELLS}, and there the excess can already reach "
                  f"{EXCESS_TIMES_CELLS[0] / FEWEST_CELLS:.0%}")
    elif cell > reach:
        reason = (f"it conducts so well (R/(omega*mu0) = {_fmt_len(reach)} is less than one cell "
                  "at its edge) that its loss has not been checked")
    else:
        least = excess_loss(resistance * omega * EPS_0 * size, cells)
        beyond = "" if frequency < small_up_to else (
            ", and not estimated above that, where the film is no longer small against the wavelength")
        return most, (
            f"up to about {most:.0%} too much at low frequency and up to about {least:.0%} at "
            f"{frequency / 1e9:.3g} GHz{beyond}, with {cells:.1f} cells of {_fmt_len(cell)} on "
            f"{_fmt_len(size)} (twice its area over its outline)")
    return 0.0, f"not estimated, because {reason}"


def warn_film_edge_loss(_w, ctx, root):
    """Report resistive films whose round or slanted edge is built of whole cells.

    A current that ends at a staircased edge leaves its charge there, and the
    field of that charge drives extra loss that falls with the cell. The number
    is the excess times the cells across the film's size a = 2 * area / outline
    length, tabled by x = R * omega * eps0 * a from discs alone in vacuum. A
    dielectric raises x and lowers the excess, so vacuum gives the upper value.
    """
    from rfx.model.film_geometry import diagnostic_film_footprints
    from rfx.model.thin_conductors import DCFilmAdmissionError, admit_dc_film, dc_film_plane
    sim = ctx.sim
    films = [i for i, tc in enumerate(sim._thin_conductors)
             if not tc.is_pec and tc.surface_impedance_f0 is None]
    if all(isinstance(sim._thin_conductors[i].shape, Box) for i in films):
        return
    if any(is_tracer(value) for value in (sim._freq_max, root.materials.eps_r, *magnetic_volumes(root.materials))):
        not_judged(None, "warn_film_edge_loss")
        return
    conductors, footprints = diagnostic_film_footprints(sim, ctx.grid)
    places, flat, rows = {}, {}, []
    for i in films:
        try:
            if i not in footprints:
                footprints[i] = admit_dc_film(conductors[i].shape, ctx.grid, snap="declared",
                                              emit=False, judge_area=False)
            places[i] = (footprints[i].normal, int(dc_film_plane(conductors[i].shape, ctx.grid)[1]))
        except DCFilmAdmissionError:
            continue

    def footprint(i):
        if i not in flat:
            flat[i] = np.asarray(footprints[i].mask, dtype=bool).any(axis=places[i][0])
        return flat[i]

    for i, place in places.items():
        tc = sim._thin_conductors[i]
        if isinstance(tc.shape, Box):
            continue
        if is_tracer(tc.sigma_bulk) or is_tracer(tc.thickness):
            not_judged(None, "warn_film_edge_loss")
            continue
        neighbours = [(footprint(j), other) for j, other in places.items()
                      if j != i and (other == place or other[0] != place[0])]
        verdict = _judge(tc.shape, tc, sim, ctx, root, place, footprint(i), neighbours)
        if verdict is not None:
            rows.append((*verdict, i, tc))
    if not rows:
        return
    rows.sort(key=lambda row: -row[0])
    listed = "; ".join(
        f"thin_conductor[{i}] ({type(tc.shape).__name__}, "
        f"{1 / float(tc.sigma_bulk * tc.thickness):.4g} ohm per square): {text}"
        for _, text, i, tc in rows[:MAX_LISTED])
    more = f"; and {len(rows) - MAX_LISTED} more" if len(rows) > MAX_LISTED else ""
    _w.warn(PreflightWarning(
        f"{len(rows)} resistive film(s) have a round or slanted edge, which is solved as steps of whole "
        f"cells. The steps can make the film's loss come out too high: {listed}{more}. The excess falls "
        "about in proportion to the cell at the edge; a printed value is the mean over the film's place on the mesh, "
        "from round discs alone in vacuum, and at one place the excess can be larger or smaller. "
        "Compare the loss on three meshes: equal results on two do not show that the excess is gone.",
        code=CODE, severity="warning", source="warn_film_edge_loss",
        **finding_subjects(ctx, objects=tuple(("_thin_conductors", row[2]) for row in rows))))
