"""Host diagnostics for already-recorded user probes, shared by run/forward."""
from __future__ import annotations

from rfx._internal._grid_metric import field_index

import jax
import numpy as np

from rfx.core.jax_utils import is_tracer


_COMPONENTS = ("ex", "ey", "ez", "hx", "hy", "hz")

_COMPONENT_AXIS = {"ex": 0, "ey": 1, "ez": 2}

SOURCE_DOMINATED_QUALIFIER = (
    "SOURCE-DOMINATED: every scored record sits on a registered "
    "source/port drive cell; not an independent ring-down witness. Add a "
    "probe away from every drive cell, somewhere the field is live"
    "."
)


def _cell_of(grid, position, component=None):
    """Yee cell of a physical position, or None when it is not resolvable.

    Point components use ``field_index``, as their source/probe constructors
    do. Extents and geometry retain the component-free node lookup. The
    co-location test is therefore "the grid puts them in the same cell",
    exactly; it is never a ``dx``-relative distance, which would be wrong
    on a graded mesh and arbitrary on a uniform one.
    """
    if grid is None or position is None:
        return None
    from rfx.lumped import _resolve_position_to_index
    try:
        position = tuple(float(c) for c in position)
        idx = (field_index(grid, position, component) if component is not None
               else _resolve_position_to_index(grid, position))
    except ValueError:
        return None
    return tuple(int(v) for v in idx)


def drive_cells(grid, *entry_groups, sim=None):
    """Yee cells occupied by registered POINT drives (sources / ports).

    Each entry is duck-typed: ``position`` is the declared drive point,
    and an entry that also carries ``extent`` (``add_port(extent=...)``,
    a wire port) drives every cell its extent spans along its
    ``component`` axis -- the same ``position``-to-``position + extent``
    span ``rfx/api/_execute.py`` builds its ``WirePort`` from.

    Point sources, lumped and wire ports, and microstrip feeds use their
    registered locations. Coax cells come from the assembled source table;
    a Floquet sheet drives its entire periodic plane. Waveguide ports
    and TFSF are not included because their plane or volume drives require
    a membership test beyond point-cell co-location.
    """
    cells: set[tuple[int, int, int]] = set()
    if sim is not None:
        from rfx._declarations import drive_groups
        point = dict(drive_groups(sim, include_passive=True))
        entry_groups = (point["_ports"], point["_msl_ports"], *entry_groups)
    for entries in entry_groups:
        for entry in entries or ():
            start = _cell_of(grid, getattr(entry, "position", None),
                             getattr(entry, "component", None) if getattr(entry, "extent", None) is None else None)
            if start is None:
                continue
            cells.add(start)
            extent = getattr(entry, "extent", None)
            axis = _COMPONENT_AXIS.get(getattr(entry, "component", None))
            if not extent or axis is None:
                continue
            end_position = [float(c) for c in entry.position]
            end_position[axis] += float(extent)
            end = _cell_of(grid, tuple(end_position))
            if end is None:
                continue
            lo, hi = sorted((start[axis], end[axis]))
            for index in range(lo, hi + 1):
                spanned = list(start)
                spanned[axis] = index
                cells.add(tuple(spanned))
    if sim is not None:
        from rfx._declarations import drive_groups
        groups = dict(drive_groups(sim))
        cached = getattr(sim, "_coax_geometry", None)
        if groups["_coaxial_ports"] and cached is not None:
            release = cached[1].coax_bore_release
            if release is not None:
                cells.update(release.source_cells)
        if grid is not None and groups["_floquet_ports"]:
            from rfx._internal._precision import resolve_coefficient_dtype
            from rfx.floquet import floquet_port_source
            for entry in groups["_floquet_ports"]:
                _, spec = floquet_port_source(grid, entry, sim._freq_max, sim._domain, 1,
                                             dtype=resolve_coefficient_dtype(sim._precision))
                cells.update(spec.cells(grid.shape))
    return frozenset(cells)


def source_dominated_columns(grid, entries, cells):
    """Probe columns whose cell is a drive cell.

    Cell co-location alone, deliberately without a component match: the
    H components of a source cell are the direct curl of the E edge the
    drive writes, so every component recorded there peaks on the drive
    pulse, not on the structure's response.
    """
    if grid is None or not cells:
        return frozenset()
    dominated = set()
    for col, entry in enumerate(entries or ()):
        cell = _cell_of(grid, getattr(entry, "position", None),
                        getattr(entry, "component", None))
        if cell is not None and cell in cells:
            dominated.add(col)
    return frozenset(dominated)


def probe_record_info(time_series, entries, internal_indices=(),
                      source_dominated=(), grid=None):
    """Numeric provenance survives JAX result trees without string leaves.

    Each item is ``(column, component_code, source_dominated_flag, i, j, k)``;
    the flag is 1 when that probe shares a Yee cell with a registered drive
    (see :func:`source_dominated_columns`), and ``(i, j, k)`` is the cell of
    the declared position (absent when unresolved), which tells co-located
    records apart. All stay integers so the selection metadata can
    ride inside a JAX result tree.

    Only columns of declared ``entries`` get an item, so a source-position
    fallback record that ``forward()`` adds when no probe is registered has
    no user provenance.
    """
    shape = getattr(time_series, "shape", ())
    count = 1 if len(shape) == 1 else shape[1] if len(shape) == 2 else 0
    internal = internal_indices or ()
    dominated = source_dominated or ()
    result = []
    for col in range(min(count, len(entries))):
        if col in internal:
            continue
        component = getattr(entries[col], "component", "?") if col < len(entries) else "?"
        code = _COMPONENTS.index(component) if component in _COMPONENTS else -1
        cell = _cell_of(grid, getattr(entries[col], "position", None)) or ()
        result.append((col, code, 1 if col in dominated else 0, *cell))
    return tuple(result)


def probe_record_settling_witness(time_series, probe_info=None, *, warn=True,
                                  source_end_index=None, dt=None, freqs=None, freq_max=None,
                                  closing_bound=None):
    """Return (dB or None, provenance) using the canonical record arithmetic.

    None provenance selects all columns with unknown component labels; an
    empty tuple selects none. Traced data are explicitly unavailable. A
    concrete result can be scored after JIT without adding this host work to
    the differentiated solver. ``warn=False`` makes repeated property reads
    quiet; the execution entry point retains the canonical coverage warning.

    Records flagged source-dominated (the probe shares a Yee
    cell with a registered drive) do not carry the verdict while any
    independent scored record exists. When they are the only scored records,
    ``qualifier`` / ``source_dominated`` retain that spatial coverage caveat.
    sensitivities are judged by a separate witness

    A record whose component and cell are known is grouped with the records
    of the same field kind in the same cell, because its rounding level is
    eps times the fields that cancel at its own point.
    """
    from rfx.sources.waveguide_port import settling_db_from_named_records

    def absent(reason, skipped=()):
        _, detail = settling_db_from_named_records(
            (), dt=dt, freqs=freqs, freq_max=freq_max, return_detail=True)
        return None, {**detail, "db": None, "worst_freq_hz": None,
                      "status": "absent", "route": None,
                      "worst_record": None, "per_record_db": {},
                      "skipped_records": list(skipped), "reason": reason,
                      "source_dominated": False,
                      "source_dominated_records": [], "qualifier": ""}

    advice = ("add a point probe (sim.add_probe(position, component)) away "
              "from every source/port drive cell — a record on the drive "
              "cell measures source turn-off, not ring-down, and is not an "
              "independent witness — and retain its time series, or "
              "use run(until_decay=...) to bound the ring-down through its "
              "stop criterion")
    if is_tracer(source_end_index) or is_tracer(time_series) or any(is_tracer(leaf) for leaf in jax.tree_util.tree_leaves(probe_info)):
        return absent("probe records or their selection are traced; inspect "
                      "the concrete result after JIT/AD evaluation")
    if time_series is None:
        return absent("this result returned no probe time series: " + advice)
    series = np.asarray(time_series)
    if series.ndim == 1:
        series = series[:, None]
    if series.ndim != 2 or series.size == 0:
        return absent("this result recorded no probe time series: " + advice)
    info = (tuple((i, -1, 0) for i in range(series.shape[1]))
            if probe_info is None else probe_info)
    if not info:
        return absent("no user probe records are selected; library-internal "
                      "witness probes are judged by their own driver: " + advice)
    named = []
    groups = {}
    scale_groups = {}
    dominated_names = set()
    for item in info:
        col, component = int(item[0]), int(item[1])
        flag = int(item[2]) if len(item) > 2 else 0
        if not 0 <= col < series.shape[1]:
            raise ValueError("settling probe metadata indexes a missing record column")
        label = _COMPONENTS[component] if 0 <= component < len(_COMPONENTS) else "?"
        name = f"probe{col}({label})"
        named.append((name, series[:, col]))
        if label != "?":
            scale_groups[name] = label
        cell = tuple(int(v) for v in item[3:6]) if len(item) > 5 else None
        if label != "?" and cell is not None and min(cell) >= 0:
            groups[name] = f"{label[0].upper()} at cell {cell}"
        if flag:
            dominated_names.add(name)
    independent = [(name, record) for name, record in named if name not in dominated_names]
    selected = independent or named
    worst, detail = settling_db_from_named_records(
        selected, return_detail=True, dt=dt, freqs=freqs, freq_max=freq_max,
        source_end_index=source_end_index, rounding_groups=groups,
        scale_groups=scale_groups, closing_bound=closing_bound)
    worst, detail = _with_static(selected, scale_groups, dt, freqs, worst, detail)
    worst, detail = _with_left_out(selected, dict(
        return_detail=True, dt=dt, freqs=freqs, freq_max=freq_max, source_end_index=source_end_index), worst, detail)
    per_record = detail["per_record_db"]
    finite = {name: value for name, value in per_record.items() if np.isfinite(value)}
    qualifier = "" if independent else SOURCE_DOMINATED_QUALIFIER
    return worst, {
        **detail, "route": "probe_records",
        "worst_record": max(finite, key=finite.get) if finite else None,
        "source_dominated": bool(qualifier),
        "source_dominated_records": sorted(dominated_names),
        "lone_records": sorted(name for name, _ in selected if name in groups
                               and [groups.get(other) for other, _ in selected]
                               .count(groups[name]) < 2),
        "qualifier": qualifier}


def _with_static(selected, scale_groups, dt, freqs, worst, detail):
    """Count what a field standing after the source adds beyond the record, for each probe that is judged at a bin.

    The constant is the one of the pole fit, so a level that still falls is a pole there and is not counted again.
    ``moving_per_bin`` is what the end of the record shows besides the constant, and ``probe_transforms`` the largest
    transform, both per field kind, for the planes that keep one step only.
    """
    from rfx.measurement.ringdown_tail import plain_dft
    from rfx.measurement.static_tail import BAR, missing_transform, with_static

    levels, tails = detail.get("levels_per_channel") or {}, detail.get("tails_per_channel") or {}
    seconds = detail.get("second_tails_per_channel") or {}
    selected = [(name, np.asarray(record)) for name, record in selected if name in levels]
    bins = np.asarray(freqs, dtype=float).reshape(-1) if freqs is not None else np.zeros(0)
    if detail["status"] == "absent" or not selected or not bins.size:
        return worst, detail
    names = [name for name, _ in selected]
    series = np.stack([record.reshape(-1) for _, record in selected], axis=1)
    n = len(series)
    spectrum = np.abs(plain_dft(series, dt, bins))
    keys = [scale_groups.get(name, name) for name in names]
    strongest = np.stack([spectrum[:, [k == key for k in keys]].max(axis=1) for key in keys], axis=1)
    read = (spectrum >= BAR * strongest) & (spectrum > 0)
    missing = missing_transform(bins, dt, n)[:, None]

    def shares(values):
        return np.divide(np.abs(values), spectrum, out=np.zeros(spectrum.shape), where=read)

    level = np.array([levels[name] for name in names]).T
    static = shares(missing * level[0])
    total = shares(missing * level[0] + np.stack([tails[name] for name in names], axis=1))
    second = shares(missing * level[1] + np.stack([seconds[name] for name in names], axis=1))
    late = np.abs(series[-max(n // 10, 1):] - level[0]).max(axis=0)
    moving, transforms = {}, {}
    for kind in {name[name.index("(") + 1] for name in names if "(" in name}:
        own = [name[name.index("(") + 1] == kind for name in names]
        moving[kind] = shares(missing * late)[:, own].max(axis=1)
        transforms.update({(kind, f): float(a) for f, a in zip(bins, spectrum[:, own].max(axis=1))})
    row = with_static({**detail, "moving_per_bin": moving, "probe_transforms": transforms}, total.max(axis=1),
                      static.max(axis=1), [names[i] for i in static.argmax(axis=1)], bins, second.max(axis=1))
    return (row["db"] if "static_reason" in row else worst), row


def _with_left_out(selected, options, worst, detail):
    """A probe too weak to be judged at any frequency withdraws a pass, unless it passes by itself.

    The strongest probe of a component sets the level below which another is not judged. A part of the structure that
    still rings behind a weak probe would then stay out of a verdict that says ``pass`` for the whole run. A record at
    the rounding level of the strongest one of its component says nothing of that part and leaves the pass.
    """
    from rfx.measurement.record_end import _ROUNDING_TAIL_EPS_MULTIPLE
    from rfx.sources.waveguide_port import settling_db_from_named_records

    rows = detail.get("dropped_per_bin") or ()
    if detail["status"] != "pass" or not rows:
        return worst, detail
    left_out = sorted(set.intersection(*(set(row["channels"]) for row in rows)))
    failed = []
    peaks = {name: float(np.max(np.abs(np.asarray(record)))) for name, record in selected}
    margin = _ROUNDING_TAIL_EPS_MULTIPLE * np.finfo(np.asarray(selected[0][1]).dtype).eps
    for name, record in selected:
        if name in left_out and peaks[name] > margin * max(peaks[other] for other in peaks if other[-3:] == name[-3:]):
            db, own = settling_db_from_named_records([(name, record)], **options)
            _, own = _with_static([(name, record)], {}, options["dt"], options["freqs"], db, own)
            if own["status"] != "pass":
                failed.append(f"{name} (alone: {own['status']})")
    detail = {**detail, "left_out_records": left_out}
    if not failed:
        return worst, detail
    return float("nan"), {
        **detail, "status": "undetermined", "db": float("nan"),
        "reason": f"{', '.join(failed)} stays below 1 % of the strongest probe of the same component at every frequency "
                  "read, so the verdict does not cover the part of the structure it stands in. Judge that part by a run "
                  "with this probe alone, or remove the probe if nothing is read there"}
