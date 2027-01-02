"""Microstrip line (MSL) port: 2D distributed port geometry, mode-profile
solve, and probe/current primitives.

The Laplace or uniform MSL port covers the full
trace cross-section (y × z under the trace) and distributes the total
port impedance Z0 as conductivity over the cross-section cells.
The experimental eigenmode launch uses an unloaded current sheet in
``msl_mode_launch``. After
the FDTD run, downstream probe planes are used to extract the
propagation constant β, characteristic impedance Z0, and the wave
amplitudes.

Production extraction (``Simulation.compute_msl_s_matrix`` /
``compute_mixed_s_matrix``, ``rfx/api/_sparams.py``) places N equally
spaced probes (:func:`msl_probe_x_coords_n`), fits them by SVD
least-squares, and assembles the S-matrix with the
multi-drive solve. The original 3-probe placement
(:func:`msl_probe_x_coords`) and the OpenEMS-style 3-probe recurrence it
was built for are retained as a geometry primitive consumed by
``validation/tmtt_paper/msl_stub_notch_tuning.py`` (via
``rfx.probes.msl_wave_decomp.register_msl_plane_probes``); it is not on
the production S-matrix path.

The math is intentionally numpy-only: extraction runs once per port,
post-simulation, on small per-frequency arrays.

Standalone calls of ``make_msl_port_sources`` keep float32 sampling; run
callers pass their dtype.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from rfx.sources._laplace import _solve_laplace_2d
from rfx.sources.msl_current import msl_loop_current as msl_loop_current
from rfx.sources.msl_half_strip import msl_half_strip, msl_solved_width, solved_width_bounds
from rfx.sources.msl_half_strip import msl_node_widths as msl_node_widths

from rfx.core.yee import EPS_0, MU_0
from rfx.sources.sources import stamp_lumped_sigma as _stamp_lumped_sigma


_C0 = 1.0 / np.sqrt(MU_0 * EPS_0)
_ETA0 = np.sqrt(MU_0 / EPS_0)



_MSL_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}

_MSL_AXIS_ROLES = {
    "+x": ("x", "y", "z", +1.0),
    "-x": ("x", "y", "z", -1.0),
    "+y": ("y", "x", "z", +1.0),
    "-y": ("y", "x", "z", -1.0),
}

_MSL_CYCLIC_PAIR = {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}

MSL_SUPPORTED_DIRECTIONS = ("+x", "-x", "+y", "-y")

MSL_REJECTED_DIRECTIONS = ("+z", "-z")


def msl_axis_roles(direction: str) -> tuple[str, str, str, float]:
    """Resolve ``direction`` to ``(propagation, width, normal, sign)`` axes.

    A microstrip port has three distinct axis roles:

    * **propagation** -- the axis the launched wave travels along, normal
      to the feed plane and to every N-probe plane;
    * **width** -- the in-board axis the trace width spans;
    * **normal** -- the substrate normal, from ground plane up to the
      trace.

    ``direction`` names the propagation axis and its sign.  The substrate
    normal is **always z**: the port's geometry contract is
    ``position = (x, y, z_lo)`` plus a scalar ``height``, and ``z_lo +
    height`` is what places the substrate.  Nothing in that contract can
    name a different normal, so the board always lies in the xy-plane and
    the free choice is which in-plane axis the feed runs along.

    That is why ``"+z"`` / ``"-z"`` are rejected rather than supported: a
    z-propagating microstrip needs its substrate normal along x or y, and
    the whole normal-axis chain would have to move with it -- the static
    Laplace cross-section solve and its ``ez_profile``, the ``"ez"``
    source component, the modal voltage ``V = sum(Ez*dz)``, and the
    trace-conductor PEC scan that walks upward from the substrate top.
    Accepting ``"+z"`` while leaving those on z would silently return a
    z-normal-flavoured answer for a board that is not oriented that way.

    Returns
    -------
    (propagation, width, normal, sign)
        Axis names ``"x"``/``"y"``/``"z"`` and ``sign`` = +1.0 / -1.0.
    """
    try:
        return _MSL_AXIS_ROLES[direction]
    except (KeyError, TypeError):
        pass
    if direction in MSL_REJECTED_DIRECTIONS:
        raise ValueError(
            f"MSL port direction={direction!r} is not supported. The "
            "microstrip port fixes the substrate normal to z -- its "
            "geometry contract is position=(x, y, z_lo) plus a scalar "
            "height, so the substrate spans z_lo..z_lo+height along z and "
            "the board lies in the xy-plane. A wave propagating along z "
            "would need the substrate normal along x or y, which this "
            "contract cannot express: the Laplace mode solve, the 'ez' "
            "source component, the modal voltage V = sum(Ez*dz) and the "
            "trace-PEC scan all reference the normal axis. Rotate the "
            "board so the feed runs along x or y "
            f"(supported: {', '.join(MSL_SUPPORTED_DIRECTIONS)}), or open "
            "an issue for a substrate-normal parameter."
        )
    raise ValueError(
        f"direction must be one of {MSL_SUPPORTED_DIRECTIONS}, got "
        f"{direction!r}"
    )


def msl_ampere_pair(direction: str) -> tuple[str, str]:
    """Right-handed transverse pair ``(a, b)`` with ``a_hat x b_hat = p_hat``.

    ``a`` and ``b`` name the axes the four closed-Ampere-loop legs run
    along, in the order :func:`msl_loop_current` expects.  Derived from
    :data:`_MSL_CYCLIC_PAIR` -- see the warning recorded there about what
    a hand-written axis swap costs.
    """
    prop, _width, _normal, _sign = msl_axis_roles(direction)
    return _MSL_CYCLIC_PAIR[prop]




@dataclass(frozen=True)
class MSLPort:
    """Microstrip line port spanning the full trace cross-section.

    The field names below are historical (they date from the x-only port)
    and are pinned by the design-IR contract, so they are read in the
    **port frame**, not literally as x/y/z.  :func:`msl_axis_roles`
    resolves ``direction`` to the three axis roles; the mapping is

    ==========  ====================  ====================
    field       ``"+x"`` / ``"-x"``   ``"+y"`` / ``"-y"``
    ==========  ====================  ====================
    ``feed_x``  x (propagation)       y (propagation)
    ``y_lo/hi`` y (trace width)       x (trace width)
    ``z_lo/hi`` z (substrate normal)  z (substrate normal)
    ==========  ====================  ====================

    Use :func:`msl_physical_point` to turn port-frame coordinates back
    into a physical ``(x, y, z)`` tuple.

    Parameters
    ----------
    feed_x : float
        Feed-plane coordinate (metres) along the PROPAGATION axis, where
        the source and termination are placed.
    y_lo, y_hi : float
        Trace extent (metres) along the WIDTH axis. ``y_hi - y_lo`` is
        the trace width.
    z_lo, z_hi : float
        Substrate extent (metres) along the NORMAL axis (always z).
        ``z_lo`` is typically the ground plane / substrate bottom;
        ``z_hi`` the top of the substrate (where the trace lies).
    direction : str
        One of :data:`MSL_SUPPORTED_DIRECTIONS` -- the direction the
        launched wave propagates away from the feed plane.
    impedance : float
        Target characteristic impedance Z0 in ohms (used to set σ).
    excitation : callable or None
        Source waveform ``f(t) -> amplitude`` (e.g. ``GaussianPulse``).
        ``None`` for a passive matched port.
    """

    feed_x: float
    y_lo: float
    y_hi: float
    z_lo: float
    z_hi: float
    direction: str
    impedance: float
    excitation: object = None
    _drive_stamps: dict = field(default_factory=dict, init=False, repr=False, compare=False)


def msl_physical_point(
    direction: str, prop_c: float, width_c: float, normal_c: float
) -> tuple[float, float, float]:
    """Assemble a physical ``(x, y, z)`` point from port-frame coordinates."""
    prop, width, normal, _sign = msl_axis_roles(direction)
    pt = [0.0, 0.0, 0.0]
    pt[_MSL_AXIS_INDEX[prop]] = float(prop_c)
    pt[_MSL_AXIS_INDEX[width]] = float(width_c)
    pt[_MSL_AXIS_INDEX[normal]] = float(normal_c)
    return (pt[0], pt[1], pt[2])


def msl_port_from_entry(pe) -> "MSLPort":
    """Build an :class:`MSLPort` from a ``_MSLPortEntry``.

    ``pe.position`` is a PHYSICAL ``(x, y, z)`` tuple: the feed coordinate
    on the propagation axis, the trace centre on the width axis, and the
    substrate bottom on the normal axis -- each already in its own slot.
    This is the single place that projection happens, so the runners,
    ``compute_msl_s_matrix`` and preflight cannot drift apart on it.
    """
    prop, width, normal, _sign = msl_axis_roles(pe.direction)
    pos = pe.position
    feed = float(pos[_MSL_AXIS_INDEX[prop]])
    centre = float(pos[_MSL_AXIS_INDEX[width]])
    base = float(pos[_MSL_AXIS_INDEX[normal]])
    return MSLPort(
        feed_x=feed,
        y_lo=centre - float(pe.width) / 2.0,
        y_hi=centre + float(pe.width) / 2.0,
        z_lo=base,
        z_hi=base + float(pe.height),
        direction=pe.direction,
        impedance=float(pe.impedance),
        excitation=pe.waveform,
    )




def _msl_grid_geometry(grid):
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.rasterize_grid import (
        coords_from_nonuniform_grid, coords_from_uniform_grid,
        cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid,
    )
    from rfx.model.graded_grid import NonUniformGrid
    coords = (coords_from_nonuniform_grid(grid) if isinstance(grid, NonUniformGrid)
              else coords_from_uniform_grid(grid))
    if any(is_tracer(x) for x in coords[:3]):
        raise NotImplementedError("MSL conductor-plane validation requires concrete mesh coordinates")
    sizes = (cell_sizes_from_nonuniform_grid(grid) if isinstance(grid, NonUniformGrid)
             else cell_sizes_from_uniform_grid(grid))
    return tuple(np.asarray(x, dtype=np.float64) for x in coords[:3]), sizes


def _msl_normal_bounds(grid, port, *, geometry=None):
    """Snap the two physical conductor planes by the sheet rule."""
    from rfx.geometry.rasterize_grid import _local_cell, _nearest_plane
    axes, sizes = geometry or _msl_grid_geometry(grid)
    nodes = axes[2]
    if len(nodes) < 2 or not np.isfinite([port.z_lo, port.z_hi]).all():
        raise ValueError("MSL port requires finite ground/trace planes on a resolved normal axis")
    if port.z_hi <= port.z_lo:
        raise ValueError("MSL port trace plane must be above its ground plane")
    from rfx._internal._periodic import interval_coordinates
    interval_coordinates(grid, 2, port.z_lo, port.z_hi)
    if 'z' in getattr(grid, 'periodic_axes', ''):
        nodes = np.append(nodes, float(grid.domain[2]))
    indices = []
    for label, position in (("ground", port.z_lo), ("trace", port.z_hi)):
        local = _local_cell(nodes, sizes[2], position)
        indices.append(_nearest_plane(nodes, position, local,
                                       what=f"MSL port {label}", axis=2))
    return tuple(indices)


def validate_msl_port_geometry(grid, port, *, pec_edge_masks=None,
                               sheet_specs=(), sheet_impedance=None, conductors=None,
                               pec_faces=(), periodic=(False, False, False),
                               name=None):
    """Require the source interval to meet its actual conductor surfaces.

    Read ORIGINAL geometry before any port clearing. Lossy sheet edges are
    observation-only; they must never be returned to the PEC zeroing path.
    This validates attachment and the open substrate interval, not modal
    accuracy or the approximation of a coarse trace width.

    Conductor sheet footprints are closed node intervals.
    """
    from rfx.measurement._msl_section_model import before_msl_geometry
    before_msl_geometry(pec_edge_masks)
    from rfx.preflight.msl_codes import msl_geometry_error, msl_text
    from rfx.boundaries.pec import realized_wall_planes
    from rfx.model.conductors import SheetConductors

    geometry = _msl_grid_geometry(grid)
    nodes, _ = geometry
    span = _msl_span(grid, port, geometry, name=name)
    ip, iw = span["prop_idx"], span["width_idx"]
    p, lower, upper = span["i_feed"], span["n_lo"], span["n_hi"]
    label = f"MSL port {name!r}" if name is not None else "MSL port"
    if len(nodes[ip]) < 2 or len(nodes[iw]) < 2:
        raise msl_geometry_error(
            msl_text(
                "attachment_axes",
                owner=label,
            ),
            subject=name,
        )
    hard = (tuple(np.zeros(grid.shape, dtype=bool) for _ in range(3))
            if pec_edge_masks is None else tuple(np.asarray(m, dtype=bool) for m in pec_edge_masks))
    if sheet_impedance is None:
        if conductors is None:
            conductors = SheetConductors(tuple(sheet_specs), tuple(periodic))
        sheet_impedance = conductors.sheet_context(pec_edge_masks)
    observed = hard
    if sheet_impedance is not None:
        observed = tuple(h | np.asarray(getattr(sheet_impedance, f"mask_e{ax}"), dtype=bool)
                         for h, ax in zip(hard, "xyz"))
    faces = set(pec_faces or ())
    domain_planes = set()
    if "z_lo" in faces:
        domain_planes.add(0)
    if "z_hi" in faces:
        domain_planes.add(grid.shape[2]-1)

    widths = span["width_nodes"]
    for axis, indices in ((ip, [p]), (iw, widths)):
        for side, boundary_node in (("lo", 0), ("hi", grid.shape[axis]-1)):
            face = f"{'xyz'[axis]}_{side}"
            if face in faces and boundary_node in indices:
                raise msl_geometry_error(
                    msl_text(
                        "attachment_wall",
                        owner=label,
                        face=face,
                    ),
                    subject=name,
                )

    def along_trace(w, k):
        if 'z' in getattr(grid, 'periodic_axes', ''):
            k %= grid.shape[2]
        if k in domain_planes:
            return True
        idx = list(msl_cell(port.direction, p, w, k))
        found = bool(observed[ip][tuple(idx)])
        if p > 0:
            idx[ip] = p-1
            found = found or bool(observed[ip][tuple(idx)])
        elif periodic[ip]:
            idx[ip] = grid.shape[ip]-1
            found = found or bool(observed[ip][tuple(idx)])
        return found

    for w in widths:
        for role, k, declared in (("ground", lower, port.z_lo), ("trace", upper, port.z_hi)):
            if not along_trace(w, k):
                if (span["width_axis"] not in getattr(grid, "periodic_axes", "")
                        and along_trace(span["w_centre"], k)):
                    lo_j = hi_j = span["w_centre"]
                    while lo_j > 0 and along_trace(lo_j - 1, k):
                        lo_j -= 1
                    while hi_j < len(nodes[iw]) - 1 and along_trace(hi_j + 1, k):
                        hi_j += 1
                    found_lo, found_hi = float(nodes[iw][lo_j]), float(nodes[iw][hi_j])
                    overhang = (found_lo - port.y_lo if w < span["w_centre"]
                                else port.y_hi - found_hi)
                    raise msl_geometry_error(
                        msl_text(
                            "attachment_width_overhang",
                            owner=label,
                            role=role,
                            width_axis=span["width_axis"],
                            width_lo_m=port.y_lo,
                            width_hi_m=port.y_hi,
                            found_lo_m=found_lo,
                            found_hi_m=found_hi,
                            overhang_m=max(0.0, overhang),
                        ),
                        subject=name,
                    )
                ij = msl_cell(port.direction, p, w, k)[:2]
                alternatives = sorted(set(realized_wall_planes(
                    observed, 2, ij=ij, periodic=periodic)) | domain_planes)
                locations = [float(nodes[2][j]) for j in alternatives]
                raise msl_geometry_error(
                    msl_text(
                        "attachment_missing",
                        owner=label,
                        role=role,
                        declared_plane_m=declared,
                        plane_index=k,
                        realized_plane_m=nodes[2][k % len(nodes[2])],
                        width_node=w,
                        observed_plane_m=locations,
                    ),
                    subject=name,
                )
        occupied = [k for k in range(lower, upper)
                    if hard[2][msl_cell(port.direction, p, w, k)]]
        if occupied:
            raise msl_geometry_error(
                msl_text(
                    "attachment_occupied",
                    owner=label,
                    lower_node=lower,
                    upper_node=upper,
                    occupied_node=occupied,
                    width_node=w,
                ),
                subject=name,
            )
        loaded = [k for k in range(lower, upper)
                  if observed[2][msl_cell(port.direction, p, w, k)]]
        if loaded:
            raise msl_geometry_error(
                msl_text(
                    "attachment_loaded",
                    owner=label,
                    loaded_node=loaded,
                    width_node=w,
                ),
                subject=name,
            )
        ij = msl_cell(port.direction, p, w, lower)[:2]
        intervening = [k for k in realized_wall_planes(observed, 2, ij=ij, periodic=periodic)
                      if lower < k < upper]
        if intervening:
            raise msl_geometry_error(
                msl_text(
                    "attachment_intervening",
                    owner=label,
                    intervening_node=intervening,
                    lower_node=lower,
                    upper_node=upper,
                ),
                subject=name,
            )


def _axis_cell_size(grid, axis: str, idx: int) -> float:
    """Return the cell size at index ``idx`` along ``axis``.

    Supports both uniform Grid and NonUniformGrid via duck typing.

    On a ``NonUniformGrid`` the per-cell sizes live in ``dx_arr``/``dy_arr``/
    ``dz`` (the NamedTuple has NO ``*_profile`` attribute), so the duck-typed
    ``getattr(grid, "dx_profile")`` path below would fall through to the scalar
    BOUNDARY ``grid.dx`` for every cell — the wrong-cell bug. Read the real
    per-cell array first. On a uniform ``Grid`` (not a ``NonUniformGrid``) this
    branch is skipped. A uniform ``Grid`` may carry ``*_profile`` attributes
    (tests inject them); use those when present, otherwise its scalar spacing.
    """
    from rfx.model.graded_grid import NonUniformGrid
    if isinstance(grid, NonUniformGrid):
        per_cell = np.asarray({"x": grid.dx_arr, "y": grid.dy_arr, "z": grid.dz}[axis])
        clamped = max(0, min(int(idx), int(per_cell.shape[0]) - 1))
        return float(per_cell[clamped])
    profile_attr = {"x": "dx_profile", "y": "dy_profile", "z": "dz_profile"}[axis]
    profile = getattr(grid, profile_attr, None)
    if profile is not None:
        n = int(np.asarray(profile).shape[0])
        clamped = max(0, min(idx, n - 1))
        return float(np.asarray(profile)[clamped])
    return float(getattr(grid, axis if axis != "x" else "dx", grid.dx))


def _axis_dual_size(grid, axis: str, idx: int) -> float:
    """E-node DUAL spacing at index ``idx`` along ``axis``.

    ``dual[k] = (d[k-1] + d[k]) / 2`` (``dual[0] = d[0]``, or the mean of the
    last and the first cell across a seam) — the control
    volume the non-uniform E update divides its curl by. Delegates to
    :func:`rfx.nonuniform.e_node_dual_spacing_at` so this repo has one
    spelling of the rule. On a uniform mesh dual == primal bit-exactly, so
    every non-``NonUniformGrid`` caller falls through to
    :func:`_axis_cell_size` and is byte-identical.

    Why the port termination needs it: the realized conductance
    of a stamped σ is ``G = σ · dual_b · dual_c / d_parallel``, fixed by the
    discrete Ampere / Joule control volume of the E node — NOT by which
    extractor later reads the port. An earlier fence claimed the MSL port was
    exempt because its V/I route is Gwarek rather than the Ampere loop;
    that reasoning is wrong and must not be reinstated.
    """
    from rfx.model.graded_grid import NonUniformGrid, e_node_dual_spacing_at
    if isinstance(grid, NonUniformGrid):
        per_cell = np.asarray(
            {"x": grid.dx_arr, "y": grid.dy_arr, "z": grid.dz}[axis],
            dtype=np.float64,
        )
        clamped = max(0, min(int(idx), int(per_cell.shape[0]) - 1))
        return float(e_node_dual_spacing_at(per_cell, clamped, grid.closes_seam(axis)))
    return _axis_cell_size(grid, axis, idx)


def _msl_yz_cells(grid, port: MSLPort) -> list[tuple[int, int, int]]:
    """Return substrate-normal E-edge indices spanning the MSL cross-section.

    The cross-section is the plane normal to the PROPAGATION axis at the
    feed coordinate, spanning the trace WIDTH axis and the substrate
    NORMAL axis. Indices are returned in physical ``(i, j, k)`` order, and
    the iteration order is width-major then normal -- for a ``"+x"`` port
    that is exactly the historical ``for j: for k:`` order over y then z.

    Substrate-normal electric edges span consecutive nodes with the trace-plane node as the exclusive upper edge bound.
    """
    return msl_cross_section_span(grid, port)["cells"]


def _msl_width_nodes(grid, port, iw, nodes, centre, half, name):
    """Closed sheet footprint and registered centre, in order before seam folding."""
    from rfx._internal._periodic import interval_coordinates
    from rfx.geometry.coverage import box_axis_sheet_nodes
    from rfx.preflight.msl_codes import msl_geometry_error, msl_text

    lo, hi = interval_coordinates(grid, iw, *solved_width_bounds(port, nodes, half))
    size = len(nodes)
    periodic = "xyz"[iw] in getattr(grid, "periodic_axes", "")
    if periodic:
        nodes = np.append(nodes, float(grid.domain[iw]))
    else:
        for end in (lo, hi):
            if not nodes[0] <= end <= nodes[-1]:
                _msl_position_to_index(grid, msl_physical_point(
                    port.direction, port.feed_x, end, port.z_lo))
    selected = np.flatnonzero(box_axis_sheet_nodes(nodes, lo, hi))
    if not selected.size:
        label = f"MSL port {name!r}" if name is not None else "MSL port"
        raise msl_geometry_error(msl_text("attachment_width", owner=label), subject=name)
    if periodic and centre == 0 and selected[0] != 0:
        centre = size
    ordered = np.union1d(selected, [centre])
    return tuple(dict.fromkeys(int(w) % size for w in ordered))


def _msl_width_aperture(grid, port, iw, nodes, half):
    """First node and node count of the declared width, with its ends rounded to nodes.

    A sheet covers the nodes inside the width; a metal volume covers both nodes
    of each cell whose centre it holds, by the rule and the band of
    ``half_open_volume_mask``. Both lie in this range, so a current loop around
    it encloses all the metal.
    """
    from rfx._internal._grid_metric import half_open_volume_mask
    from rfx._internal._periodic import interval_coordinates, interval_indices
    corners = [msl_physical_point(port.direction, port.feed_x, end, z) for end, z in
               zip(solved_width_bounds(port, nodes, half), (port.z_lo, port.z_hi), strict=True)]
    a, b = sorted(int(corner[iw]) for corner in interval_indices(grid, *corners))
    size = grid.shape[iw]
    periodic = "xyz"[iw] in getattr(grid, "periodic_axes", "")
    line = np.append(nodes, float(grid.domain[iw])) if periodic else np.asarray(nodes)
    lo, hi = sorted(interval_coordinates(grid, iw, *solved_width_bounds(port, nodes, half)))
    filled = np.flatnonzero(half_open_volume_mask((line[:-1] + line[1:]) / 2, lo, hi, np.diff(line)))
    if filled.size:
        a, b = min(a, int(filled[0])), max(b, int(filled[-1]) + 1)
    if periodic:
        return a % size, min(b - a + 1, size)
    return a, b - a + 1


def msl_cross_section_span(grid, port: MSLPort, *, require_contiguous_width=False) -> dict:
    """Feed index, width nodes and normal bounding planes of the cross-section.

    Returns a dict with ``i_feed``, ``w_lo``/``w_hi``, ``w_centre``,
    ``n_lo``/``n_hi`` (all ints) and the resolved axis
    names/indices. ``i_feed`` is the feed NODE plane; ``i_board`` is the cell
    beside it on the line's side, where the substrate is read. Every consumer that used to unpack ``c[0]``/``c[1]``/
    ``c[2]`` from :func:`_msl_yz_cells` should read this instead, so the
    axis projection lives in one place.

    ``width_nodes`` lists unique node images in interval order: the nodes
    inside the declared width, which are metal for a sheet and for a volume
    and carry the load. ``w_lo`` / ``w_hi`` round the ends of the width to
    nodes, before wrapping, and enclose the metal of both; current loops and
    the mode profile use them. Consumers requiring a
    contiguous mode/current window must request ``require_contiguous_width``.
    Width nodes are inclusive. Normal E edges use ``n_lo <= k < n_hi``;
    ``n_hi`` is the upper bounding NODE (trace plane), as extraction and
    trace searches require. ``cells`` contains edges, not that upper node.
    ``w_substrate`` is the cell just inside an upper magnetic wall, while
    ``w_centre`` stays on the wall for field measurements.
    """
    return _msl_span(grid, port, _msl_grid_geometry(grid),
                     require_contiguous_width=require_contiguous_width)


def _msl_span(grid, port, geometry, *, name=None, require_contiguous_width=False):
    prop, width, normal, sign = msl_axis_roles(port.direction)
    ip = _MSL_AXIS_INDEX[prop]
    iw = _MSL_AXIS_INDEX[width]
    inr = _MSL_AXIS_INDEX[normal]
    registered = _msl_position_to_index(grid, msl_physical_point(
        port.direction, port.feed_x, .5*(port.y_lo+port.y_hi), port.z_lo))
    feed, centre = int(registered[ip]), int(registered[iw])
    half = msl_half_strip(grid, port, axes=geometry[0])
    if half is not None:
        centre = 0 if half == "lo" else grid.shape[iw] - 1
    ws = _msl_width_nodes(grid, port, iw, geometry[0][iw], centre, half, name)
    w_lo, count = _msl_width_aperture(grid, port, iw, geometry[0][iw], half)
    if (require_contiguous_width and width in getattr(grid, "periodic_axes", "")
            and (0 in ws or w_lo == 0 or w_lo + count > grid.shape[iw])):
        raise ValueError(
            f"MSL mode/current aperture on periodic axis {width!r}: node-inclusive "
            f"width [{port.y_lo}, {port.y_hi}] m touches the seam of period "
            f"L={grid.domain[iw]} m; this operation requires a contiguous "
            "aperture with a sampling margin. Uniform run/forward loading "
            "supports the seam.")
    lower, upper = _msl_normal_bounds(grid, port, geometry=geometry)
    if upper <= lower:
        raise ValueError(
            "MSL port has no substrate-normal edge between its ground and "
            "trace planes; resolve the substrate on the mesh."
        )
    cells = [msl_cell(port.direction, feed, w, k) for w in ws for k in range(lower, upper)]
    return dict(
        prop_axis=prop, width_axis=width, normal_axis=normal, sign=sign,
        prop_idx=ip, width_idx=iw, normal_idx=inr,
        i_feed=feed, i_board=feed - int(sign < 0),
        w_lo=w_lo, w_hi=w_lo + count - 1,
        width_nodes=ws,
        w_centre=centre, w_substrate=centre - int(half == "hi"),
        n_lo=int(lower), n_hi=int(upper),
        cells=cells, half=half,
    )


def msl_normal_component(port: MSLPort) -> str:
    """The E component the MSL modal source drives: the SUBSTRATE NORMAL.

    The modal voltage is ``V = sum(E_normal * d_normal)`` down the column
    between ground and trace, so the normal component is the one the port
    must be able to drive — and the only one the runner releases from the
    realized PEC edges at the feed cross-section.  Releasing
    the two in-plane components as well opens the ground plane and the
    trace along the whole port width.
    """
    _prop, _width, normal, _sign = msl_axis_roles(port.direction)
    return "e" + normal


def msl_cell(direction: str, i_prop: int, i_width: int, i_normal: int
             ) -> tuple[int, int, int]:
    """Assemble a physical ``(i, j, k)`` index from port-frame indices."""
    prop, width, normal, _sign = msl_axis_roles(direction)
    cell = [0, 0, 0]
    cell[_MSL_AXIS_INDEX[prop]] = int(i_prop)
    cell[_MSL_AXIS_INDEX[width]] = int(i_width)
    cell[_MSL_AXIS_INDEX[normal]] = int(i_normal)
    return (cell[0], cell[1], cell[2])




def compute_msl_mode_profile(
    grid,
    port: MSLPort,
    eps_r_sub: float,
    *,
    pad_y_cells: int | None = None,
    pad_z_cells: int | None = None,
    refine: int = 4,
    fringing_extent_cells: int | None = None,
) -> dict:
    """Solve 2D Laplace for the quasi-TEM microstrip mode at the port plane.

    The Laplace solve includes fringing fields. Only columns under the
    realized strip supply the drive, each normalized to one volt.

    Parameters
    ----------
    grid : Grid (uniform)
    port : MSLPort
    eps_r_sub : float
        Substrate relative permittivity. The Laplace box uses εr=eps_r_sub
        for cells whose centre falls inside the substrate slab
        ``[port.z_lo, port.z_hi)`` and εr=1 above.
    pad_y_cells, pad_z_cells : int, optional
        Lateral / vertical padding (cells) added beyond the trace
        footprint so the Neumann far-field BC is accurate. Default
        chosen so total box ≥ 5·W laterally and ≥ 4·H above substrate.

    Returns
    -------
    dict
        ``ez_profile``  : (n_y_box, n_z_sub) float — Ez weights at each
                           substrate cell, normalised so that integrating
                           ``Ez·dz`` along z at the trace centre yields 1 V.
        ``cell_indices`` : list of (i_feed, j_grid, k_grid) tuples — the
                           FDTD-grid cells this profile applies to. j_grid
                           covers the extended (fringing) lateral range.
        ``z0_static``    : float — closed-form static Z0 (Ω).
        ``eps_eff``      : float — effective permittivity from twin solve.
        ``j_grid_lo``    : int — leftmost FDTD-grid j of the box.
        ``k_grid_lo``    : int — substrate-bottom FDTD-grid k of the box.
        ``trace_j_lo``   : int — local j-index where trace conductor sits.
        ``trace_j_hi``   : int — inclusive.
        ``half``         : the wall end of :func:`msl_half_strip`. The profile
                           is then that of the whole strip, cut at the wall.
    """
    span = msl_cross_section_span(grid, port, require_contiguous_width=True)
    width_axis = span["width_axis"]
    normal_axis = span["normal_axis"]
    j_trace_lo = span["w_lo"]
    j_trace_hi = span["w_hi"]
    k_sub_lo = span["n_lo"]
    i_feed = span["i_feed"]

    dy = float(_axis_cell_size(
        grid, width_axis, j_trace_hi - 1 if span["half"] == "lo" else j_trace_lo))
    if span["half"] == "lo":
        j_trace_lo = 2 * j_trace_lo - j_trace_hi
    elif span["half"] == "hi":
        j_trace_hi = 2 * j_trace_hi - j_trace_lo
    n_y_trace = j_trace_hi - j_trace_lo + 1
    n_z_sub = span["n_hi"] - k_sub_lo
    dz = float(_axis_cell_size(grid, normal_axis, k_sub_lo))

    H_sub = float(port.z_hi - port.z_lo)
    W_trace = float(port.y_hi - port.y_lo)

    if pad_y_cells is None:
        target = max(1, int(round(1.0 * H_sub / dy)))
        pad_y_cells = target
    if pad_z_cells is None:
        target = max(4, int(round(4.0 * H_sub / dz)))
        pad_z_cells = target

    if (width_axis in getattr(grid, "periodic_axes", "")
            and (j_trace_lo - pad_y_cells < 0
                 or j_trace_hi + pad_y_cells >= grid.shape[span["width_idx"]])):
        raise ValueError(
            f"MSL Laplace aperture on periodic axis {width_axis!r} crosses "
            "the seam; its fringing profile requires a contiguous width window.")
    j_grid_lo = max(0, j_trace_lo - pad_y_cells)
    j_grid_hi = min(grid.shape[span["width_idx"]] - 1, j_trace_hi + pad_y_cells)
    k_grid_lo = k_sub_lo
    n_y_grid = j_grid_hi - j_grid_lo + 1

    refine = max(1, int(refine))
    dy_fine = dy / refine
    dz_fine = dz / refine
    n_y_trace_fine = n_y_trace * refine
    n_z_sub_fine = n_z_sub * refine
    laplace_pad_y_fine = max(pad_y_cells * refine,
                             int(round(5.0 * W_trace / dy_fine)))
    laplace_pad_z_fine = max(pad_z_cells * refine,
                             int(round(4.0 * H_sub / dz_fine)))
    n_y_box_fine = n_y_trace_fine + 2 * laplace_pad_y_fine
    n_z_box_fine = n_z_sub_fine + laplace_pad_z_fine
    j_trace_local_lo_box_fine = laplace_pad_y_fine
    j_trace_local_hi_box_fine = laplace_pad_y_fine + (n_y_trace_fine - 1)

    eps_yz = np.ones((n_y_box_fine, n_z_box_fine), dtype=np.float64)
    eps_yz[:, : n_z_sub_fine] = float(eps_r_sub)

    trace_mask = np.zeros((n_y_box_fine, n_z_box_fine), dtype=bool)
    if n_z_sub_fine < n_z_box_fine:
        trace_mask[
            j_trace_local_lo_box_fine : j_trace_local_hi_box_fine + 1,
            n_z_sub_fine,
        ] = True
    else:
        trace_mask[
            j_trace_local_lo_box_fine : j_trace_local_hi_box_fine + 1,
            n_z_sub_fine - 1,
        ] = True

    ground_mask = np.zeros((n_y_box_fine, n_z_box_fine), dtype=bool)
    ground_mask[:, 0] = True

    phi_sub = _solve_laplace_2d(eps_yz, trace_mask, ground_mask, dy_fine, dz_fine)
    phi_air = _solve_laplace_2d(
        np.ones_like(eps_yz), trace_mask, ground_mask, dy_fine, dz_fine
    )

    def _cap_per_metre(phi: np.ndarray, eps: np.ndarray, ddy: float, ddz: float) -> float:
        gy = np.zeros_like(phi)
        gy[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2.0 * ddy)
        gy[0, :] = (phi[1, :] - phi[0, :]) / ddy
        gy[-1, :] = (phi[-1, :] - phi[-2, :]) / ddy
        gz = np.zeros_like(phi)
        gz[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2.0 * ddz)
        gz[:, 0] = (phi[:, 1] - phi[:, 0]) / ddz
        gz[:, -1] = (phi[:, -1] - phi[:, -2]) / ddz
        return float(EPS_0 * np.sum(eps * (gy * gy + gz * gz)) * ddy * ddz)

    C_sub = _cap_per_metre(phi_sub, eps_yz, dy_fine, dz_fine)
    C_air = _cap_per_metre(phi_air, np.ones_like(eps_yz), dy_fine, dz_fine)
    eps_eff = C_sub / C_air if C_air > 0 else 1.0
    z0_static = 1.0 / (_C0 * np.sqrt(C_sub * C_air)) if (C_sub > 0 and C_air > 0) else float(port.impedance)

    ez_fine = np.zeros((n_y_box_fine, n_z_sub_fine), dtype=np.float64)
    for k_loc in range(n_z_sub_fine):
        if k_loc + 1 < phi_sub.shape[1]:
            ez_fine[:, k_loc] = -(phi_sub[:, k_loc + 1] - phi_sub[:, k_loc]) / dz_fine
        else:
            ez_fine[:, k_loc] = -(phi_sub[:, k_loc] - phi_sub[:, k_loc - 1]) / dz_fine

    laplace_pad_y_coarse, crop_y_fine = divmod(laplace_pad_y_fine, refine)
    n_y_box_coarse = n_y_trace + 2 * laplace_pad_y_coarse
    ez_coarse_full = np.zeros((n_y_box_coarse, n_z_sub), dtype=np.float64)
    for j_c in range(n_y_box_coarse):
        j_f0 = crop_y_fine + j_c * refine
        j_f1 = j_f0 + refine
        for k_c in range(n_z_sub):
            k_f0 = k_c * refine
            k_f1 = (k_c + 1) * refine
            ez_coarse_full[j_c, k_c] = float(np.mean(ez_fine[j_f0:j_f1, k_f0:k_f1]))

    j_trace_coarse_lo = laplace_pad_y_coarse
    j_centre_coarse = j_trace_coarse_lo + span["w_centre"] - j_trace_lo
    dz_span = np.array(
        [_axis_cell_size(grid, normal_axis, k_grid_lo + k_c)
         for k_c in range(n_z_sub)], dtype=np.float64)
    v_centre = float(np.sum(ez_coarse_full[j_centre_coarse, :] * dz_span))
    if abs(v_centre) > 1e-30:
        ez_coarse_full = ez_coarse_full / v_centre

    box_offset = laplace_pad_y_coarse - (j_trace_lo - j_grid_lo)
    j_box_start = box_offset
    j_box_end = box_offset + n_y_grid
    j_box_start_clip = max(0, j_box_start)
    j_box_end_clip = min(n_y_box_coarse, j_box_end)
    ez_box_grid = np.zeros((n_y_grid, n_z_sub), dtype=np.float64)
    if j_box_end_clip > j_box_start_clip:
        ez_box_grid[
            (j_box_start_clip - j_box_start) : (j_box_end_clip - j_box_start), :
        ] = ez_coarse_full[j_box_start_clip:j_box_end_clip, :]

    cell_indices = []
    for j_loc in range(n_y_grid):
        j_grid = j_grid_lo + j_loc
        for k_loc in range(n_z_sub):
            k_grid = k_grid_lo + k_loc
            cell_indices.append(
                msl_cell(port.direction, i_feed, j_grid, k_grid)
            )

    return dict(
        ez_profile=ez_box_grid,
        cell_indices=cell_indices,
        z0_static=float(z0_static),
        eps_eff=float(eps_eff),
        j_grid_lo=int(j_grid_lo),
        k_grid_lo=int(k_grid_lo),
        trace_j_lo=int(j_trace_lo),
        trace_j_hi=int(j_trace_hi),
        n_z_sub=int(n_z_sub),
        half=span["half"],
        dy=float(dy),
        dz=float(dz),
        direction=str(port.direction),
        prop_idx=int(span["prop_idx"]),
        width_idx=int(span["width_idx"]),
        normal_idx=int(span["normal_idx"]),
        prop_axis=str(span["prop_axis"]),
        width_axis=str(width_axis),
        normal_axis=str(normal_axis),
    )




def setup_msl_port(grid, port: MSLPort, materials, *, mode_profile: dict | None = None):
    """Fold port impedance Z0 into σ over the cells between ground and strip.

    Cells stacked along the substrate normal are in series and the columns
    under the strip are parallel, so each column carries ``Z0 * N_y``::

        σ_cell = (N_z · d_normal) / (Z0 · N_y · d_prop · d_width)

    N_y counts each column and its magnetic image, counting a column
    on the wall itself only once. Every column has the voltage of the port.
    ``mode_profile`` from :func:`compute_msl_mode_profile` only shares that
    voltage among the cells of a column; without it every cell gets an equal
    part. The load equals Z0 on every mesh and for either choice.

    The conductivity is stamped on the substrate-normal edges only. It does
    not establish a matched termination for an arbitrary field.

    Returns the updated ``materials`` NamedTuple.

    The propagation and width spacings are dual spacings, while the substrate-normal voltage uses primal edge lengths.
    """
    from rfx.measurement._msl_section_model import before_msl_stamp
    before_msl_stamp(materials)
    port._drive_stamps.clear()
    span = msl_cross_section_span(grid, port)
    cells = span["cells"]
    if not cells:
        return materials
    n_z = span["n_hi"] - span["n_lo"]
    ax_p, ax_w, ax_n = span["prop_axis"], span["width_axis"], span["normal_axis"]
    ip, iw, inr = span["prop_idx"], span["width_idx"], span["normal_idx"]
    half = span["half"]
    wall = 0 if half == "lo" else grid.shape[iw] - 1
    n_y = sum(2 if half is not None and w != wall else 1 for w in span["width_nodes"])
    heights = np.array([_axis_cell_size(grid, ax_n, k)
                        for k in range(span["n_lo"], span["n_hi"])], dtype=np.float64)
    columns = {}
    for cell in cells:
        k_loc = cell[inr] - span["n_lo"]
        d_norm = heights[k_loc]
        if mode_profile is None:
            unit_field = 1 / (n_z * d_norm)
        else:
            j = cell[iw]
            if j not in columns:
                column = np.asarray(mode_profile["ez_profile"][j - mode_profile["j_grid_lo"]],
                                    dtype=np.float64)
                voltage = float(np.sum(column * heights))
                if not voltage > 0:
                    raise ValueError(
                        f"MSL launch profile carries no voltage under the strip at {ax_w} node {j}")
                columns[j] = column / voltage
            unit_field = float(columns[j][k_loc])
        sigma_cell = (n_z * d_norm) / (
            port.impedance * n_y * _axis_dual_size(grid, ax_p, cell[ip])
            * _axis_dual_size(grid, ax_w, cell[iw]))
        port._drive_stamps[tuple(cell)] = (sigma_cell, unit_field)
        materials = _stamp_lumped_sigma(materials, tuple(cell), sigma_cell,
                                        msl_normal_component(port))
    return materials




@dataclass(frozen=True)
class _ScaledWaveform:
    """Wrap a base waveform and scale its output by a constant."""

    base: object
    scale: float

    def __call__(self, t):
        return self.base(t) * self.scale


def make_msl_port_sources(grid, port: MSLPort, materials, n_steps,
                          *, mode_profile: dict | None = None, dtype=jnp.float32):
    """Drive w volts through this port's own stamped load.

    setup_msl_port records each actual sigma and its unit-voltage field.
    The uniform field is 1/(n_z*d_normal). The Laplace profile is normalized
    per column in setup_msl_port. Cb is read
    from the realized update materials, including all other loads.
    """
    if port.excitation is None:
        return []
    from rfx._internal._uniform_specs import SourceSpec
    from rfx.sources.port_drive import port_drive_waveform

    if not port._drive_stamps:
        raise ValueError("setup_msl_port must stamp this port before building its drive")
    specs = []
    for cell, (sigma_port, unit_field) in port._drive_stamps.items():
        waveform = port_drive_waveform(
            grid, cell, "ez", port.excitation, n_steps, materials,
            sigma_port=sigma_port, unit_field=unit_field, dtype=dtype)
        specs.append(SourceSpec(i=int(cell[0]), j=int(cell[1]), k=int(cell[2]),
                                component="ez", waveform=waveform))
    return specs


def _msl_position_to_index(grid, pos):
    """Grid-agnostic physical-position -> index lookup.

    ``rfx.grid.Grid`` exposes ``position_to_index`` as a method; the
    ``NonUniformGrid`` NamedTuple does NOT — its lookup is the free
    function ``rfx.nonuniform.position_to_index`` (cumulative cell-edge,
    so it is graded-aware). Duck-types over both.
    """
    method = getattr(grid, "position_to_index", None)
    if callable(method):
        return method(pos)
    from rfx.model.graded_grid import position_to_index as _nu_position_to_index
    return _nu_position_to_index(grid, pos)


def _msl_coord_for_index(grid, axis: str, target_i: int) -> float:
    """Physical coordinate along ``axis`` of a (clamped) grid index.

    Graded-mesh aware. On a uniform ``Grid`` this is the legacy
    ``(clamped - pad_lo) * grid.dx`` and is byte-identical (``Grid`` has
    no ``*_arr``). On a ``NonUniformGrid`` ``grid.dx`` is ONLY the
    boundary cell, so the index must be converted to a physical
    coordinate via the cumulative cell-edge sum of the interior per-cell
    profile (mirroring ``_range_to_slice_nu`` in
    ``rfx/runners/nonuniform.py``). Indices are clamped into the
    in-domain range. (In the leading-CPML region ``u<0`` the uniform
    branch returns a negative coord while the NU branch clamps to
    ``edges[0]=0``; valid probe placement never targets that region.)
    """
    n_axis = int(getattr(grid, {"x": "nx", "y": "ny", "z": "nz"}[axis]))
    pad = int(getattr(grid, f"pad_{axis}_lo", 0))
    if axis in getattr(grid, 'periodic_axes', ''):
        from rfx.model.graded_grid import unwrapped_node
        return grid.node_of(axis, grid.index_of(axis, unwrapped_node(grid, axis, target_i)))
    clamped = max(0, min(int(target_i), n_axis - 1))
    u = clamped - pad
    arr_attr = {"x": "dx_arr", "y": "dy_arr", "z": "dz"}[axis]
    from rfx.model.graded_grid import NonUniformGrid
    if not isinstance(grid, NonUniformGrid):
        return float(u * grid.dx)
    per_cell = getattr(grid, arr_attr, None)
    if per_cell is None:
        return float(u * grid.dx)
    pad_hi = int(getattr(grid, f"pad_{axis}_hi", 0))
    from rfx.model.graded_grid import interior_cells
    interior = interior_cells(np.asarray(per_cell, dtype=float), pad, pad_hi)
    edges = np.insert(np.cumsum(interior), 0, 0.0)
    u_c = max(0, min(u, len(edges) - 1))
    return float(edges[u_c])


def _msl_x_for_index(grid, target_i: int) -> float:
    """x-axis alias of :func:`_msl_coord_for_index` (external callers)."""
    return _msl_coord_for_index(grid, "x", target_i)


def msl_sampled_node_coordinates(grid, port: MSLPort, coordinates) -> tuple[float, ...]:
    """Physical E nodes selected by the DFT registration index lookup.

    The registration's nominal coordinate can differ slightly from the
    float64 geometry spine. Report the node actually sampled, without
    changing the registration or the numerical fields.
    """
    from rfx.geometry.rasterize_grid import (
        coords_from_nonuniform_grid, coords_from_uniform_grid,
    )
    from rfx.model.graded_grid import NonUniformGrid

    axis, _, _, _ = msl_axis_roles(port.direction)
    axes = (coords_from_nonuniform_grid(grid) if isinstance(grid, NonUniformGrid)
            else coords_from_uniform_grid(grid))
    nodes = np.asarray(getattr(axes, axis), dtype=float)
    result = []
    for coordinate in coordinates:
        if not np.isfinite(float(coordinate)):
            raise ValueError("MSL probe coordinate must be finite")
        point = msl_physical_point(port.direction, coordinate, msl_solved_width(grid, port)[0], port.z_lo)
        index = _msl_position_to_index(grid, point)[_MSL_AXIS_INDEX[axis]]
        result.append(float(nodes[index]))
    return tuple(result)


def msl_h_plane_stencil(grid, port: MSLPort, e_plane_coordinate: float) -> dict:
    """Resolve the H samples bracketing the actual voltage E-node plane.

    DFT registration uses E-node coordinates for every component. H with
    index i is physically at the propagation-axis cell centre i, not at
    E-node i. Return both registration coordinates and physical H locations
    so the distinction is explicit. Direction changes the current sign,
    not the underlying Yee placement of these samples.
    """
    from rfx.geometry.rasterize_grid import (
        centres_from_nonuniform_grid,
        centres_from_uniform_grid,
        coords_from_nonuniform_grid,
        coords_from_uniform_grid,
    )
    from rfx.model.graded_grid import NonUniformGrid

    coordinate = float(e_plane_coordinate)
    if not np.isfinite(coordinate):
        raise ValueError("MSL voltage plane coordinate must be finite")
    axis, _, _, _ = msl_axis_roles(port.direction)
    axis_index = _MSL_AXIS_INDEX[axis]
    if isinstance(grid, NonUniformGrid):
        coords = coords_from_nonuniform_grid(grid)
        centres = centres_from_nonuniform_grid(grid, coords)
    else:
        coords = coords_from_uniform_grid(grid)
        centres = centres_from_uniform_grid(grid)
    nodes = np.asarray(getattr(coords, axis), dtype=float)
    h_coords = np.asarray(getattr(centres, axis), dtype=float)
    declared_periodic = axis in getattr(grid, 'periodic_axes', '')
    if declared_periodic:
        from rfx._internal._periodic import plane_coordinate
        coordinate = plane_coordinate(grid, axis_index, coordinate)
    if not declared_periodic and not nodes[0] <= coordinate <= nodes[-1]:
        raise ValueError("MSL voltage plane must lie inside the grid")
    y_inside = msl_solved_width(grid, port)[0]
    point = msl_physical_point(port.direction, coordinate, y_inside, port.z_lo)
    index = int(_msl_position_to_index(grid, point)[axis_index])
    if not declared_periodic and not 0 < index < len(nodes) - 1:
        raise ValueError(
            "MSL current needs two H planes bracketing the voltage plane; "
            "move the first probe inside the grid")
    indices = ((index - 1) % len(nodes), index) if declared_periodic else (index - 1, index)
    registration = tuple(float(nodes[i]) for i in indices)
    samples = tuple(float(h_coords[i]) for i in indices)
    if declared_periodic and index == 0:
        samples = (samples[0] - float(grid.domain[axis_index]), samples[1])
    target = float(nodes[index])
    if not (np.isfinite(samples).all() and samples[0] < target < samples[1]):
        raise ValueError("MSL H samples do not bracket the voltage E-node")
    for expected, position in zip(indices, registration):
        point = msl_physical_point(port.direction, position, y_inside, port.z_lo)
        if int(_msl_position_to_index(grid, point)[axis_index]) != expected:
            raise ValueError(
                "MSL H-plane coordinate resolves to a different grid index; "
                "the required current stencil is not addressable")
    span = samples[1] - samples[0]
    weights = ((samples[1] - target) / span, (target - samples[0]) / span)
    return dict(axis=axis, e_index=index, h_indices=indices,
                registration_coordinates=registration, sample_coordinates=samples,
                voltage_coordinate=target, weights=weights)


def msl_collocate_h_planes(left, right, weights):
    """Interpolate equal-shaped H phasors while preserving dtype and AD.

    Geometry supplies physical-coordinate weights. There is no beta/model
    dependent phase correction: both travelling directions are retained.
    """
    left = jnp.asarray(left)
    right = jnp.asarray(right)
    if left.shape != right.shape:
        raise ValueError("MSL bracketing H planes must have identical shapes")
    if left.dtype != right.dtype:
        raise ValueError("MSL bracketing H planes must have identical dtypes")
    if not jnp.issubdtype(left.dtype, jnp.inexact):
        raise ValueError("MSL bracketing H planes must use floating or complex data")
    w_left, w_right = (jnp.asarray(w, dtype=left.dtype) for w in weights)
    return w_left * left + w_right * right


def msl_probe_x_coords(
    grid,
    port: MSLPort,
    n_offset_cells: int = 5,
    n_spacing_cells: int = 3,
) -> tuple[float, float, float]:
    """Return three downstream probe x-coordinates for 3-probe extraction.

    The first probe is ``n_offset_cells`` cells from the feed plane; the
    remaining two are spaced by ``n_spacing_cells`` further along the
    propagation direction.  Indices are clamped into the valid grid
    range so callers always receive in-domain physical coordinates.
    Graded-mesh aware (see :func:`_msl_x_for_index`).
    """
    prop, _w, _n, sign_f = msl_axis_roles(port.direction)
    idx = _msl_position_to_index(
        grid, msl_physical_point(port.direction, port.feed_x, msl_solved_width(grid, port)[0], port.z_lo)
    )
    i_feed = int(idx[_MSL_AXIS_INDEX[prop]])
    sign = int(sign_f)
    i1 = i_feed + sign * n_offset_cells
    i2 = i1 + sign * n_spacing_cells
    i3 = i2 + sign * n_spacing_cells
    if prop in getattr(grid, 'periodic_axes', ''):
        from rfx._internal._periodic import interval_coordinates
        from rfx.model.graded_grid import unwrapped_node
        interval_coordinates(grid, _MSL_AXIS_INDEX[prop], *(unwrapped_node(grid, prop, i) for i in (i_feed, i3)))
    return (
        _msl_coord_for_index(grid, prop, i1),
        _msl_coord_for_index(grid, prop, i2),
        _msl_coord_for_index(grid, prop, i3),
    )


def msl_probe_x_coords_n(
    grid,
    port: MSLPort,
    n_probes: int,
    n_offset_cells: int = 5,
    n_spacing_cells: int = 3,
) -> tuple[float, ...]:
    """Return ``n_probes`` downstream probe x-coordinates.

    Generalises :func:`msl_probe_x_coords` to N >= 3 probes for the
    N-probe least-squares wave-decomposition extractor. Probe ``n`` sits
    ``n_offset_cells + n * n_spacing_cells`` cells from the feed plane,
    along the propagation direction. Indices are clamped into the valid
    grid range so callers always receive in-domain physical coordinates.
    """
    if n_probes < 3:
        raise ValueError(f"n_probes must be >= 3, got {n_probes}")
    prop, _w, _n, sign_f = msl_axis_roles(port.direction)
    idx = _msl_position_to_index(
        grid, msl_physical_point(port.direction, port.feed_x, msl_solved_width(grid, port)[0], port.z_lo)
    )
    i_feed = int(idx[_MSL_AXIS_INDEX[prop]])
    sign = int(sign_f)
    if prop in getattr(grid, 'periodic_axes', ''):
        from rfx._internal._periodic import interval_coordinates
        from rfx.model.graded_grid import unwrapped_node
        end = i_feed + sign * (n_offset_cells + (n_probes - 1) * n_spacing_cells)
        interval_coordinates(grid, _MSL_AXIS_INDEX[prop], *(unwrapped_node(grid, prop, i) for i in (i_feed, end)))
    return tuple(
        _msl_coord_for_index(
            grid, prop, i_feed + sign * (n_offset_cells + n * n_spacing_cells)
        )
        for n in range(n_probes)
    )
