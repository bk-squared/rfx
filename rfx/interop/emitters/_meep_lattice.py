"""The rfx lattice behind the Meep emitter: realized Box cells, absorber pads and Yee indices.

:mod:`rfx.interop.emitters.meep` reads the document; this module asks rfx's own
functions what rfx builds from it, on a :class:`rfx.grid.Grid` made from the
same domain, mesh step and resolved face depths:

- the cells a Box occupies: ``box_axis_volume`` at the cell centres, with its
  band that puts a face declared on the domain face onto the realized one,
  folded over ``_fill_image_range`` on a periodic axis as ``periodic_mask``
  folds it;
- the Boxes rfx refuses: ``_subcell_axes`` / ``_refuse_subcell`` for a PEC Box
  thinner than a cell, ``_refuse_zero_cells`` for one that holds no cell centre;
- the faces a PEC Box continues through: ``extend_shapes_into_cpml_pad`` with
  the occupied-face rule of ``continued_conductor_shape``;
- what the absorber pads hold: the per-transverse-cell rule of
  ``extend_cpml_pad_materials``, replayed on the dielectric Boxes that reach a
  pad's source cells;
- the Yee index of a point: ``admit_point`` and ``field_index``;
- the designs rfx's ``run()`` refuses when it builds the grid, prepares the
  solve and admits its dispatch: rfx's importer rebuilds the ``Simulation``,
  ``sim._build_grid()`` builds rfx's grid with its wall axes judged under the
  document's snap and must give this lattice, ``solve_conductors`` prepares
  the solve on it, and ``sim._dispatch_plan`` admits the run.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np

from rfx.interop._errors import UnsupportedDesignFeature

_AXES = ("x", "y", "z")
_TOL = 1.0e-9
_VACUUM = (1.0, 1.0, 0.0, 0.0)
_PAD_RULE = (
    "rfx copies cell 0 through a lo pad and cell n through a hi pad, or cell n-1 where cell n is vacuum in the "
    "composite and cell n-1 is neither vacuum nor a pole medium, per transverse cell, axis by axis in x, y, z "
    "order; it copies eps_r, sigma, mu_r and chi3, leaving pole masks in place")


def refuse(construct: str, reason: str) -> UnsupportedDesignFeature:
    """The emitter's one refusal: the construct and the reason it has no Meep counterpart."""
    return UnsupportedDesignFeature(f"Meep emitter cannot project {construct}: {reason}")


class BoxEntry(NamedTuple):
    """One Box of the paint list and the medium values rfx's pad rule reads.

    ``paint`` is its index in the document's geometry list.  ``statics`` is
    ``(epsilon, mu, D_conductivity)`` of the Meep medium, equal exactly when
    ``(eps_r, mu_r, sigma)`` are; ``dynamic`` is ``(E_chi3, susceptibilities)``.
    """

    paint: int
    what: str
    name: str
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    metal: bool
    statics: tuple[float, float, float]
    dynamic: tuple[float, tuple]


class RealizedBox(NamedTuple):
    """The Block of one Box, in metres, and the faces it continues through."""

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    continued: tuple[str, ...]


class _Lattice(NamedTuple):
    grid: Any
    nodes: tuple
    centres: Any
    sizes: tuple
    faces: tuple
    pads: tuple[tuple[int, int], ...]
    shape: tuple[int, ...]
    counts: tuple[int, ...]
    periodic: tuple[bool, ...]


def realized_grid(*, freq_max: float, extent: Sequence[float], dx_m: float, records: Sequence,
                  budget: int, periodic: str) -> Any:
    """The uniform rfx ``Grid`` of the declaration, on its resolved face depths."""
    from rfx.grid import Grid

    try:
        domain = (float(extent[0]), float(extent[1]), float(extent[2]))
        return Grid(freq_max=freq_max, domain=domain, dx=dx_m, cpml_layers=budget, periodic_axes=periodic,
                    boundary_depths=tuple(records))
    except ValueError as exc:
        raise refuse(f"the domain {tuple(extent)!r} m at dx={dx_m!r} m", str(exc)) from exc


def yee_point(grid: Any, position: Sequence[float], component: str, *, what: str, unit_m: float,
              allow_in_absorber: bool) -> tuple[tuple[float, float, float], list[str]]:
    """Meep point of rfx's Yee entry for *component* at *position*, and the moves from the declaration.

    rfx admits the point (``admit_point``: a pad position needs
    ``allow_in_absorber``) and resolves it with ``field_index``: the nearest
    node, wrapped on a periodic axis, and one edge inward for a component that
    would sit past the last node of a wall axis.
    """
    from rfx._internal._grid_metric import field_index
    from rfx.errors import RfxRefusal
    from rfx.model.point_placement import admit_point

    point = tuple(float(v) for v in position)
    try:
        admit_point(grid, point, allow_in_absorber=allow_in_absorber, label=what)
        index = field_index(grid, point, component)
    except (RfxRefusal, ValueError) as exc:
        raise refuse(f"{what} at {point!r} m", str(exc)) from exc
    dx = float(grid.dx)
    pads = tuple(int(p) for p in grid.axis_pads)
    nodes = [int(index[a]) - pads[a] for a in range(3)]
    shifts = [f"{_AXES[a]} {point[a]!r} m -> {nodes[a] * dx!r} m" for a in range(3)
              if abs(nodes[a] * dx - point[a]) > _TOL * dx]
    if component[0] == "e":
        offset = [0.5 if a == "xyz".index(component[1]) else 0.0 for a in range(3)]
    else:
        offset = [0.0 if a == "xyz".index(component[1]) else 0.5 for a in range(3)]
    x, y, z = ((n + o) * dx / unit_m for n, o in zip(nodes, offset))
    return (x, y, z), shifts


def _lattice_differences(emitted: Any, built: Any) -> list[str]:
    def facts(grid: Any) -> dict[str, Any]:
        found: dict[str, Any] = {"shape": tuple(int(n) for n in grid.shape), "dx": float(grid.dx),
                                 "periodic axes": "".join(a for a in _AXES if a in grid.periodic_axes)}
        found.update({f"pad {a}_{s}": int(getattr(grid, f"pad_{a}_{s}")) for a in _AXES for s in ("lo", "hi")})
        return found

    ours, theirs = facts(emitted), facts(built)
    return [f"{key} {ours[key]!r} here, {theirs[key]!r} in rfx" for key in ours if ours[key] != theirs[key]]


def refuse_what_rfx_refuses(document: dict, grid: Any) -> Any:
    """Rebuild the default solve, check dispatch, cell Courant, Kerr and poles in UPML, and omit preflight."""
    from rfx.errors import RfxRefusal
    from rfx.interop import simulation_from_design
    from rfx.model.conductors import solve_conductors
    from rfx.model.pole_stability import refuse_subluminal_cells
    from rfx.boundaries.setup import refuse_kerr_in_upml

    model = None
    try:
        sim = simulation_from_design(document)
        built = sim._build_grid()
        differences = _lattice_differences(grid, built)
        if not differences:
            model = solve_conductors(sim, built, nonuniform=False, n_devices=1, realization_options=(False, False),
                                     report_only=False)
            sim._check_stencil_order_supported(distributed=False)
            sim._dispatch_plan(mode="run", n_steps=None, num_periods=20.0)
            cells = model.assembly[0]
            if np.min(np.asarray(cells.eps_r)) < 1 or np.min(np.asarray(cells.mu_r)) < 1:
                refuse_subluminal_cells(cells, built, periodic=model.periodic)
            if sim._boundary == "upml" and model.assembly[6] is not None:
                refuse_kerr_in_upml(model.assembly[6], built)
            if sim._boundary == "upml" and any(spec is not None for spec in model.assembly[1:3]):
                raise ValueError("boundary='upml' does not yet support dispersion")
    except (RfxRefusal, ValueError, NotImplementedError) as exc:
        raise refuse("a design rfx refuses", str(exc)) from exc
    if differences:
        raise refuse("this design on rfx's grid",
                     "the grid rfx's run() builds with sim._build_grid() is not the emitter's, so the Meep cell "
                     "would not be rfx's grid: " + "; ".join(differences))
    return model


def _lattice(grid: Any) -> _Lattice:
    from rfx.geometry.rasterize_grid import (
        cell_sizes_from_uniform_grid, centres_from_uniform_grid, coords_from_uniform_grid, volume_domain_faces,
    )

    coords = coords_from_uniform_grid(grid)
    faces = volume_domain_faces(grid) or (None, None, None)
    pads = tuple((int(getattr(grid, f"pad_{a}_lo")), int(getattr(grid, f"pad_{a}_hi"))) for a in _AXES)
    periodic = tuple(a in grid.periodic_axes for a in _AXES)
    shape = tuple(int(n) for n in grid.shape)
    counts = tuple(n - lo - hi - (0 if p else 1) for n, (lo, hi), p in zip(shape, pads, periodic))
    return _Lattice(grid, (coords.x, coords.y, coords.z), centres_from_uniform_grid(grid),
                    tuple(cell_sizes_from_uniform_grid(grid)), tuple(faces), pads, shape, counts, periodic)


def _axis_cells(lattice: _Lattice, box: Any, axis: int, what: str) -> tuple[int, int]:
    """Cells ``[start, stop)`` rfx selects for *box* on *axis*: padded indices, unwrapped by period."""
    from rfx.geometry.coverage import box_axis_volume

    line = lattice.centres[axis]
    lo, hi = float(box.corner_lo[axis]), float(box.corner_hi[axis])
    images: Sequence[int] = (0,)
    if lattice.periodic[axis]:
        from rfx._internal._periodic import _fill_image_range
        images = _fill_image_range(lattice.grid, box, axis)
    length, count = float(lattice.grid.domain[axis]), lattice.shape[axis]
    cells: list[int] = []
    for k in images:
        mask = box_axis_volume(line + k * length if k else line, lo, hi, lattice.sizes[axis], lattice.faces[axis])
        cells.extend(int(i) + k * count for i in np.flatnonzero(np.asarray(mask)))
    if not cells:
        return 0, 0
    start, stop = min(cells), max(cells) + 1
    if len(set(cells)) != stop - start:
        raise refuse(f"{what} on the periodic axis {_AXES[axis]}",
                     "rfx's periodic images of this Box fill no single run of cells, which one Block cannot paint")
    return start, stop


def _period(lattice: _Lattice, axis: int, start: int, stop: int) -> tuple[int, int]:
    count = lattice.counts[axis]
    shift = (start // count) * count
    return (0, count) if stop - start >= count else (start - shift, stop - shift)


def _wrapped(lattice: _Lattice, axis: int, cells: tuple[int, int]) -> list[tuple[int, int]]:
    if not lattice.periodic[axis]:
        return [(max(cells[0], 0), min(cells[1], lattice.shape[axis]))]
    start, stop = _period(lattice, axis, *cells)
    count = lattice.counts[axis]
    return [(start, stop)] if stop <= count else [(start, count), (0, stop - count)]


def _continued_conductor(lattice: _Lattice, box: Any, cells: Sequence[tuple[int, int]]) -> Any:
    """The box ``continued_conductor_shape`` solves for a PEC *box* realized on *cells*."""
    from rfx.geometry.smoothing import extend_shapes_into_cpml_pad

    occupied: set[tuple[int, str]] = set()
    for axis, (start, stop) in enumerate(cells):
        lo_pad, hi_pad = lattice.pads[axis]
        for side, pad, index in (("lo", lo_pad, lo_pad), ("hi", hi_pad, lattice.shape[axis] - 2 - hi_pad)):
            if pad and start <= index < stop:
                occupied.add((axis, side))
    pairs, _ = extend_shapes_into_cpml_pad([(box, 1.0)], lattice.nodes, lattice.pads,
                                           declared_domain=lattice.grid.domain, occupied_faces=occupied,
                                           conductor=True)
    return pairs[0][0]


def realize_boxes(grid: Any, entries: Sequence[BoxEntry], *, continue_conductors: bool
                  ) -> tuple[dict[int, RealizedBox], list[str]]:
    """Each Box as the Block of the cells rfx realizes for it, continued as rfx fills the pads.

    A Box rfx refuses is refused with rfx's message: a PEC Box thinner than one
    cell on an axis, or any Box that holds no cell centre. A PEC Box spans the
    cells of the box ``continued_conductor_shape`` grows through each absorbing
    face it reaches (*continue_conductors* is rfx's gate: an absorbing legacy
    boundary with layers). A dielectric Box spans its own cells, continued to
    the outer cell edge through a lo face where it covers cell 0, and through a
    hi face where it covers cell n or is the cell-(n-1) fallback for some
    transverse cell; the pads those Blocks paint in Meep's order are compared
    with this module's replay of ``extend_cpml_pad_materials`` and any
    difference is refused. Returns the
    Blocks by entry index and the header notes this design triggers.
    """
    from rfx.errors import RfxRefusal
    from rfx.geometry.csg import Box
    from rfx.geometry.rasterize_grid import _refuse_subcell, _refuse_zero_cells, _subcell_axes

    lattice = _lattice(grid)
    dx = float(grid.dx)
    ranges: dict[int, list[tuple[int, int]]] = {}
    faces: dict[int, dict[str, str]] = {}
    moved: list[str] = []
    for entry in entries:
        box = Box(entry.lo, entry.hi)
        own = [_axis_cells(lattice, box, axis, entry.what) for axis in range(3)]
        try:
            if entry.metal:
                subcell = _subcell_axes(entry.lo, entry.hi, lattice.nodes, lattice.sizes)
                if subcell:
                    _refuse_subcell(subcell, box, entry.name)
            if any(stop <= start for start, stop in own):
                if entry.metal:
                    _refuse_zero_cells(box, entry.name, "PEC volume")
                _refuse_zero_cells(box, entry.name, "Material volume", cell_sizes=lattice.sizes,
                                   centres=lattice.centres)
        except RfxRefusal as exc:
            raise refuse(f"{entry.what}, a Box of {entry.name!r}", str(exc)) from exc
        for axis, (start, stop) in enumerate(own):
            for side, declared, edge in (("lo", entry.lo[axis], start), ("hi", entry.hi[axis], stop)):
                realized = (edge - lattice.pads[axis][0]) * dx
                if abs(realized - declared) > _TOL * dx:
                    moved.append(f"{entry.what} {_AXES[axis]}_{side} {declared:.9g} m -> {realized:.9g} m "
                                 f"({(realized - declared) / dx:+.3g} cell)")
        ranges[entry.paint], faces[entry.paint] = own, {}
        if entry.metal and continue_conductors:
            grown = _continued_conductor(lattice, box, own)
            for axis in range(3):
                for side, before, after in (("lo", box.corner_lo, grown.corner_lo),
                                            ("hi", box.corner_hi, grown.corner_hi)):
                    if float(after[axis]) != float(before[axis]):
                        faces[entry.paint][f"{_AXES[axis]}_{side}"] = "conductor rule"
            ranges[entry.paint] = [_axis_cells(lattice, grown, axis, entry.what) for axis in range(3)]
    for index, rules in _pad_continuation(lattice, [e for e in entries if not e.metal], ranges).items():
        faces[index].update(rules)
    blocks = {entry.paint: _block(lattice, entry, ranges[entry.paint],
                                  () if entry.metal else tuple(faces[entry.paint]))
              for entry in entries}
    notes: list[str] = []
    if moved:
        notes.append(
            "[box faces] rfx realizes a Box as the cells whose centres lie in its half-open window (box_axis_volume, "
            "whose band puts a face declared on the domain face onto the realized one; over the periodic images on "
            "a periodic axis), and each Box covers those cells, so these declared faces moved to cell "
            "edges: " + "; ".join(moved) + ".")
    continued = [f"{entry.what} through "
                 + ", ".join(f"{face} ({rule})" for face, rule in sorted(faces[entry.paint].items()))
                 for entry in entries if faces[entry.paint]]
    if continued:
        notes.append(
            f"[pad continuation] {_PAD_RULE}. It grows a PEC Box through each absorbing face its cells reach (cell 0 "
            "or cell n-1) or its declared face reaches (the conductor rule of continued_conductor_shape). These Blocks "
            "run to the outer cell edge through the faces named, and the pads they paint in Meep's order were "
            "checked against the emitter's replay of extend_cpml_pad_materials: " + "; ".join(continued) + ".")
    return {index: RealizedBox(lo, hi, tuple(sorted(faces[index]))) for index, (lo, hi) in blocks.items()}, notes


def _block(lattice: _Lattice, entry: BoxEntry, cells: Sequence[tuple[int, int]], extend: Sequence[str]
           ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    dx = float(lattice.grid.dx)
    lo: list[float] = []
    hi: list[float] = []
    for axis, (start, stop) in enumerate(cells):
        size = lattice.shape[axis]
        if lattice.periodic[axis]:
            start, stop = _period(lattice, axis, start, stop)
        else:
            start = 0 if f"{_AXES[axis]}_lo" in extend else max(start, 0)
            stop = size - 1 if f"{_AXES[axis]}_hi" in extend else min(stop, size - 1)
        if stop <= start:
            raise refuse(f"{entry.what}, a Box of {entry.name!r}",
                         f"rfx realizes it only in the node-provider cell past the outer {_AXES[axis]}_hi wall, "
                         "which no Meep pixel holds")
        lo.append((start - lattice.pads[axis][0]) * dx)
        hi.append((stop - lattice.pads[axis][0]) * dx)
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def _pad_continuation(lattice: _Lattice, entries: Sequence[BoxEntry], ranges: dict[int, list[tuple[int, int]]]
                      ) -> dict[int, dict[str, str]]:
    """Faces each dielectric Block continues through, checked against a replay of ``extend_cpml_pad_materials``.

    Only Boxes that cover a pad's source cell (cell 0, n-1 or n) or a pad cell
    take part: the fill reads nothing else. Coverage is constant between the
    Boxes' cell edges, so the fill is replayed on those runs of cells, with
    cells 0, n-1 and n as runs of their own.
    """
    absorbing = [axis for axis in range(3) if any(lattice.pads[axis])]

    def touches(cells: list[tuple[int, int]]) -> bool:
        return any((lattice.pads[a][0] and cells[a][0] <= lattice.pads[a][0])
                   or (lattice.pads[a][1] and cells[a][1] >= lattice.pads[a][0] + lattice.counts[a])
                   for a in absorbing)

    boxes = [entry for entry in entries if touches(ranges[entry.paint])]
    if not boxes:
        return {}
    starts: list[np.ndarray] = []
    covers: list[list[np.ndarray]] = [[] for _ in boxes]
    for axis in range(3):
        size, count = lattice.shape[axis], lattice.counts[axis]
        lo_pad, hi_pad = lattice.pads[axis]
        points = {0, size}
        if not lattice.periodic[axis]:
            points.add(size - 1)
        if lo_pad:
            points |= {lo_pad, lo_pad + 1}
        if hi_pad:
            points |= {lo_pad + count - 1, lo_pad + count, lo_pad + count + 1}
        spans = [_wrapped(lattice, axis, ranges[entry.paint][axis]) for entry in boxes]
        points |= {edge for span in spans for run in span for edge in run}
        line = np.array(sorted(p for p in points if 0 <= p < size))
        starts.append(line)
        for j, span in enumerate(spans):
            covered = np.zeros(line.size, dtype=bool)
            for start, stop in span:
                covered |= (line >= start) & (line < stop)
            covers[j].append(covered)
    cells = (starts[0].size, starts[1].size, starts[2].size)
    owner = np.full(cells, -1, dtype=np.min_scalar_type(-len(boxes)))
    for j in range(len(boxes)):
        owner[np.ix_(*covers[j])] = j

    def table(values: list, empty: tuple) -> np.ndarray:
        ids: dict[Any, int] = {empty: 0}
        return np.array([ids.setdefault(v, len(ids)) for v in values] + [0], dtype=np.min_scalar_type(len(values)))

    statics = table([(*e.statics, e.dynamic[0]) for e in boxes], _VACUUM)
    dynamic = table([e.dynamic[1] for e in boxes], ())
    vacuum = statics == 0
    pole = np.array([bool(e.dynamic[1]) for e in boxes] + [False])
    filled = owner.copy()
    extend_lo: list[set[int]] = [set(), set(), set()]
    extend_hi: list[dict[int, str]] = [{}, {}, {}]
    for axis in absorbing:
        line, count = starts[axis], lattice.counts[axis]
        lo_pad, hi_pad = lattice.pads[axis]
        view = np.moveaxis(filled, axis, 0)
        if lo_pad:
            first = int(np.searchsorted(line, lo_pad))
            view[line < lo_pad] = view[first]
            extend_lo[axis] = {j for j in range(len(boxes)) if covers[j][axis][first]}
        if hi_pad:
            outer, inner = int(np.searchsorted(line, lo_pad + count)), int(np.searchsorted(line, lo_pad + count - 1))
            out_owner, in_owner = view[outer].copy(), view[inner].copy()
            fallback = vacuum[out_owner] & ~vacuum[in_owner] & ~pole[in_owner]
            view[line >= lo_pad + count] = np.where(fallback, in_owner, out_owner)
            extend_hi[axis] = {int(j): "cell n-1" for j in np.unique(in_owner[fallback])}
            extend_hi[axis].update({j: "cell n" for j in range(len(boxes)) if covers[j][axis][outer]})
    meep = np.full(cells, -1, dtype=np.min_scalar_type(-len(boxes)))
    for j in range(len(boxes)):
        reach: list[np.ndarray] = []
        for axis in range(3):
            covered = covers[j][axis].copy()
            lo_pad = lattice.pads[axis][0]
            if j in extend_lo[axis]:
                covered |= starts[axis] < lo_pad
            if j in extend_hi[axis]:
                covered |= starts[axis] >= lo_pad + lattice.counts[axis]
            reach.append(covered)
        meep[np.ix_(*reach)] = j
    wrong = (statics[filled] != statics[meep]) | (dynamic[owner] != dynamic[meep])
    for axis in range(3):
        if not lattice.periodic[axis]:
            np.moveaxis(wrong, axis, 0)[starts[axis] >= lattice.shape[axis] - 1] = False
    if wrong.any():
        cell = tuple(int(k) for k in np.argwhere(wrong)[0])
        raise _pad_refusal(lattice, boxes, starts, cell, (int(filled[cell]), int(owner[cell]), int(meep[cell])),
                           dynamic)
    rules: dict[int, dict[str, str]] = {}
    for j, entry in enumerate(boxes):
        faces = {f"{_AXES[a]}_lo": "cell 0" for a in range(3) if j in extend_lo[a]}
        faces.update({f"{_AXES[a]}_hi": extend_hi[a][j] for a in range(3) if j in extend_hi[a]})
        if faces:
            rules[entry.paint] = faces
    return rules


def _pad_refusal(lattice: _Lattice, boxes: Sequence[BoxEntry], starts: Sequence[np.ndarray], cell: tuple[int, ...],
                 owners: tuple[int, int, int], dynamic: np.ndarray) -> UnsupportedDesignFeature:
    def name(j: int) -> str:
        return "vacuum" if j < 0 else f"{boxes[j].what} ({boxes[j].name!r})"

    faces: list[str] = []
    for axis, k in enumerate(cell):
        start, (lo_pad, hi_pad) = int(starts[axis][k]), lattice.pads[axis]
        if lo_pad and start < lo_pad:
            faces.append(f"{_AXES[axis]}_lo")
        elif hi_pad and start >= lo_pad + lattice.counts[axis]:
            faces.append(f"{_AXES[axis]}_hi")
    filled, raw, meep = owners
    rfx = name(filled)
    if dynamic[filled] != dynamic[raw]:
        rfx = (f"the eps_r, sigma, mu_r and chi3 of {name(filled)} with "
               + ("no poles" if dynamic[raw] == 0 else f"the poles of {name(raw)}"))
    return refuse(f"the Blocks in the absorber pad of {' and '.join(faces) or 'the domain'}",
                  f"rfx's pad fill puts {rfx} there and the Blocks, each continued through a face as a whole or not at "
                  f"all, put {name(meep)}; {_PAD_RULE}")
