"""Where and when each sample of a recorded field sits.

A field array returned by a uniform-grid run -- ``Result.snapshots[comp]`` or
one component of ``Result.state`` -- is indexed on the PADDED Yee lattice: the
CPML cells are included, in the same index space as ``grid.shape``,
``grid.position_to_index`` and ``grid.node_of``. This module turns those
indices into positions in metres and frame numbers into times in seconds, so a
reader never has to re-derive rfx's lattice layout.

Positions
    Coordinates are in the model frame: ``0`` is the lower corner of the
    domain declared in ``Simulation(domain=...)`` (the first interior E node),
    so CPML samples have negative coordinates on the low side and coordinates
    beyond the domain on the high side. E node ``i`` sits at
    ``x_i = (i - pad_lo) * dx`` (``rfx.geometry.rasterize_grid``'s uniform node
    formula, the same one ``Grid.node_of`` evaluates). Each component sits half
    a cell above the node along the axes listed in its stagger:

    ======  ===================================  ================
    comp    sample of ``F[i, j, k]``             stagger (cells)
    ======  ===================================  ================
    ``ex``  ``(x_{i+1/2}, y_j, z_k)``            ``(1/2, 0, 0)``
    ``ey``  ``(x_i, y_{j+1/2}, z_k)``            ``(0, 1/2, 0)``
    ``ez``  ``(x_i, y_j, z_{k+1/2})``            ``(0, 0, 1/2)``
    ``hx``  ``(x_i, y_{j+1/2}, z_{k+1/2})``      ``(0, 1/2, 1/2)``
    ``hy``  ``(x_{i+1/2}, y_j, z_{k+1/2})``      ``(1/2, 0, 1/2)``
    ``hz``  ``(x_{i+1/2}, y_{j+1/2}, z_k)``      ``(1/2, 1/2, 0)``
    ======  ===================================  ================

    The E rows are the lattice ownership contract's index convention
    (``rfx/boundaries/pec.py``). The H rows follow from
    ``rfx.core.yee.update_h``: ``H`` is built from FORWARD differences of E
    (``Hx`` from ``Ez[j+1] - Ez[j]`` and ``Ey[k+1] - Ey[k]``), so each H sample
    sits half a cell above the E samples it differences. The last sample along
    a staggered axis (index ``n - 1``) lies half a cell beyond the last node;
    the solver carries it but it is outside the node span.

Times
    One scan step updates H first and E second (``make_core_step`` in
    ``rfx/simulation.py``), starting from zero fields at ``t = 0``. After ``s``
    completed steps E holds ``E(s * dt)`` and H holds ``H((s - 1/2) * dt)`` --
    the same convention rfx's own flux DFT uses (E at ``step * dt``, H at
    ``step * dt - dt/2``). ``Result.state`` is the state after
    ``int(state.step)`` steps; a snapshot frame is the state after the step
    count in :attr:`SnapshotAxes.steps`.

Uniform-grid runs, including multi-device runs, record snapshots. Graded
multi-device runs also record snapshots. Single-device graded runs record fixed-length snapshots. Subgridded
lanes do not record snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple

import numpy as np

_COMPONENTS = ("ex", "ey", "ez", "hx", "hy", "hz")
_AXIS_NAMES = ("x", "y", "z")

_YEE_STAGGER = {
    "ex": (0.5, 0.0, 0.0),
    "ey": (0.0, 0.5, 0.0),
    "ez": (0.0, 0.0, 0.5),
    "hx": (0.0, 0.5, 0.5),
    "hy": (0.5, 0.0, 0.5),
    "hz": (0.5, 0.5, 0.0),
}


@dataclass(frozen=True, eq=False)
class SnapshotAxes:
    """Positions and times of the samples in one recorded field array.

    One per component, in ``Result.snapshot_axes[comp]`` or from
    :func:`snapshot_axes`. The array it describes has dimensions ``dims``:
    ``"frame"`` first, then the spatial axes kept by the recording, in
    ``x, y, z`` order. Every array here is read-only float64 (``steps`` is
    int64).

    Attributes
    ----------
    component : str
        ``"ex"`` ... ``"hz"``.
    dims : tuple of str
        Axis names of the recorded array, e.g. ``("frame", "x", "y")`` for a
        slice normal to z, ``("frame", "x", "y", "z")`` for a full field.
    coords : dict[str, ndarray]
        For each spatial axis in ``dims``, the coordinate in metres of every
        sample along that axis, in the model frame (see the module docstring).
        ``len(coords[a])`` equals the array's extent along ``a``; it includes
        the CPML cells.
    stagger : (float, float, float)
        This component's offset from the E node, in cells, per axis.
    slice_axis : str or None
        ``"x"``, ``"y"`` or ``"z"`` for a slice, ``None`` for the full field.
    slice_index : int or None
        The recorded ``SnapshotSpec.slice_index``, a PADDED lattice index (the
        same index space as ``grid.shape`` and ``grid.position_to_index``,
        CPML cells counted), normalised to be non-negative.
    slice_coord : float or None
        Position in metres of the plane this component's slice samples lie
        on. It includes the component's own stagger along the slice axis, so
        one ``slice_index`` gives different planes for different components
        (``ez`` at ``k`` lies on ``z_{k+1/2}``, ``ex`` at ``k`` on ``z_k``).
    interval : int
        ``SnapshotSpec.interval`` of the run.
    n_steps : int
        Time steps the run completed.
    steps : ndarray of int64
        Steps completed when each frame was taken: global multiples of
        ``interval`` greater than ``SnapshotSpec.start_step`` through ``n_steps``.
    times_s : ndarray of float64
        Time in seconds of each frame: ``steps * dt`` for E components,
        ``(steps - 1/2) * dt`` for H components.
    dt : float
        The run's time step in seconds. Where traced cell widths set the step, ``dt`` and ``times_s`` are JAX
        values that keep their derivative.
    """

    component: str
    dims: tuple
    coords: Mapping[str, np.ndarray]
    stagger: tuple
    slice_axis: str | None
    slice_index: int | None
    slice_coord: float | None
    interval: int
    n_steps: int
    steps: np.ndarray
    times_s: np.ndarray
    dt: float


def _readonly(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


def _check_component(component) -> str:
    if component not in _COMPONENTS:
        raise ValueError(
            f"field component must be one of {_COMPONENTS}, got {component!r}")
    return component


def _check_snapshot_grid(grid) -> None:
    from rfx.grid import Grid
    from rfx.nonuniform import NonUniformGrid

    if not isinstance(grid, (Grid, NonUniformGrid)):
        raise NotImplementedError(
            f"snapshot sample positions require Grid or NonUniformGrid, got {type(grid).__name__}")


def validate_snapshot_spec(snapshot, n_steps: int | None = None) -> int:
    """Refuse a malformed ``SnapshotSpec`` and return its interval.

    ``interval`` must be an integer >= 1 (``bool`` refused), every component
    one of ``ex, ey, ez, hx, hy, hz``, ``slice_axis`` one of ``None, 0, 1, 2``
    and ``slice_index`` ``None`` or an integer. ``start_step`` must be a
    non-negative integer (bool refused), less than ``n_steps`` when given.
    """
    start = snapshot.start_step
    if (isinstance(start, bool) or not isinstance(start, (int, np.integer))
            or start < 0):
        raise ValueError(
            f"SnapshotSpec.start_step must be an integer >= 0 (bool refused), got {start!r}")
    if n_steps is not None and start >= n_steps:
        raise ValueError(
            f"SnapshotSpec.start_step must be < n_steps={n_steps}, got {start}")
    interval = snapshot.interval
    if (isinstance(interval, bool)
            or not isinstance(interval, (int, np.integer))
            or int(interval) < 1):
        raise ValueError(
            f"SnapshotSpec.interval must be an integer >= 1 (record a frame "
            f"every `interval` time steps), got {interval!r}")
    comps = tuple(snapshot.components)
    if not comps:
        raise ValueError("SnapshotSpec.components is empty")
    for comp in comps:
        _check_component(comp)
    axis = snapshot.slice_axis
    if axis is not None and (isinstance(axis, bool) or axis not in (0, 1, 2)):
        raise ValueError(
            f"SnapshotSpec.slice_axis must be None, 0, 1 or 2, got {axis!r}")
    idx = snapshot.slice_index
    if idx is not None and (isinstance(idx, bool)
                            or not isinstance(idx, (int, np.integer))):
        raise ValueError(
            f"SnapshotSpec.slice_index must be None or an integer padded "
            f"lattice index, got {idx!r}")
    return int(interval)


def snapshot_frame_steps(n_steps: int, interval: int, start_step: int = 0) -> np.ndarray:
    """Global interval multiples in ``(start_step, n_steps]``.

    Keeps ``n_steps // interval - start_step // interval`` frames.
    A valid window with no interval multiple returns an empty array.
    """
    n_steps, interval = int(n_steps), int(interval)
    if interval < 1:
        raise ValueError(f"interval must be >= 1, got {interval}")
    if (isinstance(start_step, bool)
            or not isinstance(start_step, (int, np.integer)) or start_step < 0
            or start_step >= n_steps):
        raise ValueError("SnapshotSpec.start_step must be an integer >= 0 and < n_steps (bool refused)")
    return np.arange((int(start_step) // interval + 1) * interval,
                     n_steps + 1, interval, dtype=np.int64)


def field_sample_coords(grid, component: str) -> dict[str, np.ndarray]:
    """Coordinates in metres of every sample of one full field array.

    For the ``(nx, ny, nz)`` arrays of ``Result.state`` and of a full-field
    snapshot on a uniform or graded ``grid``: ``{"x": (nx,), "y": (ny,), "z": (nz,)}``,
    float64, in the model frame, CPML cells included (see the module
    docstring for the layout). The field ``F[i, j, k]`` of ``component`` sits
    at ``(x[i], y[j], z[k])``.

    In 2-D mode the z axis holds one sample and its coordinate is nominal.
    On an axis whose cell widths are traced the coordinates are JAX values
    that keep their derivative with respect to the widths.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.rasterize_grid import coords_from_uniform_grid, coords_from_nonuniform_grid
    from rfx.nonuniform import NonUniformGrid

    comp = _check_component(component)
    _check_snapshot_grid(grid)
    nodes = (coords_from_nonuniform_grid(grid) if isinstance(grid, NonUniformGrid)
             else coords_from_uniform_grid(grid))
    out = {}
    for ax, name in enumerate(_AXIS_NAMES):
        node, cells = (nodes.x, nodes.y, nodes.z)[ax], grid.cells(ax)
        if is_tracer(node) or is_tracer(cells):
            out[name] = node + cells * 0.5 if _YEE_STAGGER[comp][ax] else node
            continue
        node = np.array(node, dtype=np.float64)
        out[name] = _readonly(node + cells * 0.5 if _YEE_STAGGER[comp][ax] else node)
    return out


def snapshot_axes(grid, snapshot, n_steps: int, *,
                  dt: float | None = None) -> dict[str, SnapshotAxes]:
    """Positions and times of the frames a run with ``snapshot`` records.

    Needs no run: ``grid`` is the grid the run steps on
    (``sim._build_grid()``, or ``result.grid`` afterwards), ``snapshot`` the
    ``SnapshotSpec`` and ``n_steps`` the number of time steps. ``dt`` is the
    run's time step; it defaults to ``grid.dt``, which is the step of every
    uniform run except ``stencil_order=4`` (whose step is derated, and whose
    ``Result.snapshot_axes`` carries the real one). Returns
    ``{component: SnapshotAxes}``; a run returns the same thing in
    ``Result.snapshot_axes``.

    A ``SnapshotSpec`` with ``slice_axis`` set and ``slice_index=None``
    records the full field, as it always has; its axes say so
    (``slice_axis is None``).
    """
    interval = validate_snapshot_spec(snapshot, n_steps)
    from rfx.core.jax_utils import is_tracer
    _check_snapshot_grid(grid)
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    dt = grid.dt if dt is None else dt
    dt = dt if is_tracer(dt) else float(dt)
    steps = snapshot_frame_steps(n_steps, interval, snapshot.start_step)
    sliced = snapshot.slice_axis is not None and snapshot.slice_index is not None
    axis = int(snapshot.slice_axis) if sliced else None
    index = None
    if sliced:
        n = int(grid.shape[axis])
        index = int(snapshot.slice_index)
        if not -n <= index < n:
            raise ValueError(
                f"SnapshotSpec.slice_index={index} is outside axis "
                f"{_AXIS_NAMES[axis]!r}, which has {n} padded samples")
        index %= n
    out = {}
    for comp in snapshot.components:
        full = field_sample_coords(grid, comp)
        if sliced:
            name = _AXIS_NAMES[axis]
            kept = tuple(a for a in _AXIS_NAMES if a != name)
            slice_coord = full[name][index]
            slice_coord = slice_coord if is_tracer(slice_coord) else float(slice_coord)
        else:
            name = None
            kept = _AXIS_NAMES
            slice_coord = None
        half = 0.5 if comp.startswith("h") else 0.0
        times = (steps.astype(np.float64) - half) * dt
        out[comp] = SnapshotAxes(
            component=comp,
            dims=("frame",) + kept,
            coords={a: full[a] for a in kept},
            stagger=_YEE_STAGGER[comp],
            slice_axis=name,
            slice_index=index,
            slice_coord=slice_coord,
            interval=interval,
            n_steps=n_steps,
            steps=_readonly(steps.copy()),
            times_s=times if is_tracer(times) else _readonly(times),
            dt=dt,
        )
    return out


class SnapshotPiece(NamedTuple):
    """One scan of a snapshot-recording run (see :func:`plan_snapshot_pieces`).

    ``kind``: ``"plain"`` (a scan of the step), ``"blocks"`` (a scan over
    blocks of ``interval`` steps, each an inner scan followed by a frame) or
    ``"rec"`` (a scan of the step that also outputs every step's frame).
    ``start`` and ``length`` are in steps from the segment's first step.
    ``frame_rows`` are the rows of the piece (0-based, within the piece)
    after which a frame is kept.
    """
    kind: str
    start: int
    length: int
    frame_rows: tuple


def plan_snapshot_pieces(n: int, lo: int, interval: int) -> list:
    """How ``run()`` scans ``n`` steps (global steps ``lo, lo+1, ...``) when
    it records a frame after every step whose completed-step count is a
    multiple of ``interval``.

    Pure Python; returns :class:`SnapshotPiece` rows in step order. First a
    ``plain`` head up to the next multiple (only when ``lo`` is not one,
    inside a misaligned ``report_every`` chunk), then ``blocks``, then a
    ``plain`` tail after the last multiple.

    A one-step ``plain`` piece is not left on its own unless the segment IS
    one step: XLA removes a loop that runs once and inlines its body, which
    fuses that step with what follows and moved the last bit of Ex/Ey on a
    PEC box (arm64 CPU, 0.1-1 ULP). It is joined with ONE step of a
    neighbour into a ``rec`` piece of two or three steps: a neighbouring
    ``plain`` piece gives its adjacent step, an adjacent ``rec`` piece grows
    by one, and a ``blocks`` neighbour gives its adjacent block's adjacent
    step and keeps the rest of that block as a ``plain`` piece of
    ``interval - 1`` steps. A ``rec`` piece therefore holds at most three
    frames before its unwanted rows are dropped, whatever the interval.
    """
    n, lo, m = int(n), int(lo), int(interval)
    if m < 1 or n < 0:
        raise ValueError(f"need interval >= 1 and n >= 0, got {m}, {n}")
    head = min((-lo) % m, n)
    n_blocks = (n - head) // m
    tail = n - head - n_blocks * m
    runs = []
    if head:
        runs.append(["plain", head])
    if n_blocks:
        runs.append(["blocks", n_blocks * m])
    if tail:
        runs.append(["plain", tail])

    while len(runs) > 1:
        i = next((k for k, (kind, length) in enumerate(runs)
                  if kind == "plain" and length == 1), None)
        if i is None:
            break
        cands = [j for j in (i - 1, i + 1) if 0 <= j < len(runs)]
        rank = {"plain": 0, "rec": 1, "blocks": 2}
        j = min(cands, key=lambda k: (rank[runs[k][0]], runs[k][1]))
        kind, length = runs[j]
        right = j > i
        if kind == "rec":
            new = [["rec", length + 1]]
        elif kind == "plain":
            rest = [["plain", length - 1]] if length > 2 else []
            merged = ["rec", 2 if length != 2 else 3]
            new = [merged] + rest if right else rest + [merged]
        else:
            others = [["blocks", length - m]] if length > m else []
            part = [["plain", m - 1]] if m > 1 else []
            if right:
                new = [["rec", 2]] + part + others
            else:
                new = others + part + [["rec", 2]]
        runs[min(i, j):max(i, j) + 1] = new

    pieces, start = [], 0
    for kind, length in runs:
        if kind == "blocks":
            rows = tuple(range(m - 1, length, m))
        else:
            rows = tuple(r for r in range(length)
                         if (lo + start + r + 1) % m == 0)
            if kind == "plain":
                rows = rows[-1:] if rows and rows[-1] == length - 1 else ()
        pieces.append(SnapshotPiece(kind, start, length, rows))
        start += length
    return pieces


def snapshot_extractor(snapshot):
    """The slicing a run applies to its state to record one frame.

    Returns ``take(state) -> list`` of arrays, one per component, in
    ``snapshot.components`` order. The full field when ``slice_axis`` or
    ``slice_index`` is ``None``.
    """
    comps = tuple(snapshot.components)
    axis = snapshot.slice_axis
    index = snapshot.slice_index

    def take(st):
        snaps = []
        for comp in comps:
            field = getattr(st, comp)
            if axis is not None and index is not None:
                sl = [slice(None)] * 3
                sl[axis] = index
                field = field[tuple(sl)]
            snaps.append(field)
        return snaps

    return take


def admit_graded_snapshot(snapshot, n_steps, **options):
    """Admit fixed-length graded snapshots before any stepping."""
    if snapshot is None:
        return
    validate_snapshot_spec(snapshot, n_steps)
    unsupported = [name for name, value in options.items()
                   if value is not None and value is not False and value != 0]
    if unsupported:
        raise NotImplementedError(
            "SnapshotSpec.start_step recording on the graded path does not support "
            + ', '.join(unsupported))


def admit_uniform_snapshot(snapshot, n_steps, *, checkpoint_segments=None,
                           stop_fn=None, gradient='autodiff'):
    """Admit a uniform schedule and name unsupported late-window compositions."""
    interval = validate_snapshot_spec(snapshot, n_steps)
    if snapshot.start_step > 0:
        unsupported = ('checkpoint_segments' if checkpoint_segments is not None
                       else 'stop_fn' if stop_fn is not None
                       else "gradient='adjoint'" if gradient == 'adjoint' else None)
        if unsupported:
            raise NotImplementedError(
                f"SnapshotSpec.start_step > 0 is not supported with {unsupported}")
    return interval


def refuse_bloch_snapshot(snapshot, tfsf):
    """Bloch envelopes cannot be presented as physical snapshot frames."""
    from rfx.sources.tfsf import is_tfsf_2d
    if snapshot is not None and tfsf is not None and is_tfsf_2d(tfsf):
        raise NotImplementedError(
            "snapshot / SnapshotSpec.start_step recording is not supported on the complex Bloch TFSF path; read the final state or probes")


def admit_run_snapshot(snapshot, n_steps, *, refinement=None):
    """Validate public run requests before dispatch to an unsupported lane."""
    if snapshot is None:
        return
    validate_snapshot_spec(snapshot, n_steps)
    if snapshot.start_step > 0 and refinement is not None:
        raise NotImplementedError(
            "SnapshotSpec.start_step > 0 is not supported on the subgridded path")
