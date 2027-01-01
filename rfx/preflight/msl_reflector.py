"""The microstrip downstream-reflector scan, out of ``rfx.preflight.msl``.

Moved verbatim to bring ``rfx/preflight/msl.py`` back under its
line count in ``scripts/ci/file_size_baseline.json``. ``rfx.preflight.msl``
re-exports the name, so every existing import and the facade
``rfx.api._preflight`` keep resolving it there; ``msl_probe_clearance_for_port``
reads it as a global of that module.
"""

from __future__ import annotations

import numpy as np

from rfx.preflight._subjects import SubjectMessage
from rfx.preflight.msl_codes import msl_text

MSL_NEIGHBOUR_GAP_H_SUB = 2.0


def scanned_strip(grid, pe):
    """The port's strip for the scan. On a magnetic wall only its outer edge is in the domain."""
    from rfx.preflight._common import local_cell
    from rfx.sources.msl_port import _MSL_AXIS_INDEX, msl_axis_roles, msl_half_strip, msl_port_from_entry

    axis = _MSL_AXIS_INDEX[msl_axis_roles(pe.direction)[1]]
    centre, width = float(pe.position[axis]), float(pe.width)
    half = msl_half_strip(grid, msl_port_from_entry(pe))
    edges = [centre + sign * width / 2 for end, sign in (("lo", -1), ("hi", 1)) if end != half]
    periodic = "xyz"[axis] in getattr(grid, "periodic_axes", "")
    return dict(y_feed=centre, w_trace=width, half=half, h_sub=float(pe.height),
                width_period=float(grid.domain[axis]) if periodic else None,
                width_cell=min(local_cell(grid, axis, edge) for edge in edges))


def msl_nearest_downstream_reflector(
    geometry,
    *,
    x_probe: float,
    x_feed: float,
    y_feed: float,
    w_trace: float,
    dx: float,
    domain_y: float,
    direction: str,
    resolve_material=None,
    thin_conductors=(),
    pec_sigma_threshold: float = 1e6,
    signed_front_distance: bool = False,
    width_cell: float | None = None,
    ground_plane: float | None = None,
    ground_cell: float | None = None,
    port_position=None,
    grid=None,
    half: str | None = None,
    h_sub: float | None = None,
    width_period: float | None = None,
):
    """Distance from ``x_probe`` to the nearest downstream conductor edge.

    Walks every registered CONDUCTOR and returns
    ``(distance_m, label, unevaluated)`` for the nearest one at or beyond
    ``x_probe`` along the propagation direction — ``(inf, None,
    unevaluated)`` when nothing qualifies. ``unevaluated`` is the list of
    conductors this scan could NOT place (one string each); it is what
    lets the caller distinguish "nothing is nearby" from "I could not
    look".

    By default a probe inside a candidate has zero distance, preserving
    the auto-placement contract. ``signed_front_distance=True`` instead
    returns its signed distance to the candidate's entering boundary;
    this is needed when reporting how far an observation has passed it.

    What counts as a conductor includes:

    * **PEC-PROMOTED materials** — a conductor registered with
      ``sigma >= 1e6`` under any other name. That is the common case for
      imported CAD, where every conductor may be called ``"metal"``. The
      test is the assembler's own predicate,
      :func:`rfx.model.materials.assembled_as_pec`, with
      ``resolve_material`` (normally ``sim._resolve_material``) and
      ``pec_sigma_threshold``. Without a resolver the name is resolved
      against the material library, as the assembler would resolve it.
    * **non-``Box`` shapes** — ``Sheet``, ``MeshShape``, CSG
      results. Any shape with a ``bounding_box()`` is placed by that
      box; a bounding box OVERSTATES a non-convex outline, which is the
      conservative direction for a clearance advisory (it can only bring
      the reported reflector nearer, never push it away). A shape with no
      usable bounding box goes to ``unevaluated`` instead of being
      skipped in silence.

    ``thin_conductors`` (normally ``sim._thin_conductors``) are scanned
    too: a thin PEC sheet, a DC-fold lossy sheet and a
    ``surface_impedance_f0`` sheet are all metal to a wave on the line,
    and the f0 one is in neither ``pec_mask`` nor
    ``materials.sigma``, so nothing else would ever see it.

    Observed consequence of the old scan: on a board whose reflectors were
    all thin conductors, it found none. Probe 0 then sat well inside this
    repo's own downstream rule (``msl_min_probe_clearance``) and its
    upstream rule (``5*h_sub``), and two further probes landed physically
    on metal -- with nothing warned. The old scan read only volumetric
    ``geometry``, so a board built from sheets was invisible to it.

    ``dx`` is the local rasterization resolution at the feed along
    propagation; ``width_cell`` is the smaller resolution at the two trace
    edges on its width axis. Legacy callers that supply only ``dx`` retain
    their cubic tolerance. ``half`` is the end of the width axis whose magnetic
    wall halves the strip; a conductor that meets it counts with its image.

    Axis generality: the parameter names are the ``"+x"``-frame
    names. ``x_probe`` / ``x_feed`` are coordinates on the PROPAGATION axis,
    ``y_feed`` is the trace centreline on the WIDTH axis and ``domain_y``
    that axis's domain extent — the two axes are resolved from ``direction``
    via :func:`~rfx.sources.msl_port.msl_axis_roles`, so a ``"+y"`` port
    compares box y-extents along the feed axis and box x-extents across the
    trace width. Callers pass coordinates already projected onto those roles.

    Exclusions:

    * **the line being measured** — any trace-width box
      (|y-extent − w_trace| ≤ dx, y-range containing the feed centreline)
      whose x-range contains the FEED plane. This covers the through-line
      AND a port's own feed trace; the old rule (x-extent ≥ 80 % of an
      inter-port-extent estimate) missed the latter for '-x' ports —
      measured d=0 false positive against the port's OWN output feed
      (validation/crossval/07_sheen_lpf.py known-residual note) — and its
      '+x' extent estimate evaluated to the CPML thickness instead of the
      far-wall coordinate (latent arithmetic bug, now moot: the estimate
      is gone). A same-width series element that does NOT contain the
      feed plane is a genuine discontinuity and is still counted.
    * **conductors beside the line**, more than ``MSL_NEIGHBOUR_GAP_H_SUB``
      substrate heights ``h_sub`` from the strip's edge on the width axis,
      measured across the seam as well when that axis repeats with
      ``width_period``. One edge of a grounded strip, pour or wall at two
      heights reflects less than -34 dB (static cross-sections, permittivity
      1 to 10.2). A neighbour that resonates still shows in S11; it is then
      part of the device. Without ``h_sub`` no conductor is excluded this way.
    * **ground conductors** entirely at or below ``ground_plane`` on the
      substrate-normal axis, independent of their width. If that reference
      is unavailable, retain the legacy width ≥ 80 % of domain heuristic.
    """
    from rfx.geometry.csg import Box as _Box
    from rfx.sources.msl_port import _MSL_AXIS_INDEX, msl_axis_roles

    if width_cell is None:
        width_cell = dx
    _prop_ax, _width_ax, _n_ax, sign = msl_axis_roles(direction)
    if port_position is not None and ground_plane is None:
        ground_plane = float(port_position[_MSL_AXIS_INDEX[_n_ax]])
        if grid is not None and ground_cell is None:
            from rfx.preflight._common import local_cell
            ground_cell = local_cell(grid, _n_ax, ground_plane)
    _ip = _MSL_AXIS_INDEX[_prop_ax]
    _iw = _MSL_AXIS_INDEX[_width_ax]
    _in = _MSL_AXIS_INDEX[_n_ax]
    nearest_d = float("inf")
    nearest_label = None
    unevaluated: list[str] = []

    from types import SimpleNamespace as _NS
    from rfx.core.jax_utils import is_tracer as _is_tracer
    from rfx.model.materials import assembled_as_pec

    def _library_material(name):
        from rfx.materials.library import MATERIAL_LIBRARY
        return _NS(sigma=MATERIAL_LIBRARY[name].get("sigma", 0.0))

    _resolver = _NS(
        _resolve_material=(resolve_material if resolve_material is not None
                           else _library_material),
        _PEC_SIGMA_THRESHOLD=pec_sigma_threshold)

    def _is_conductor(material_name) -> bool:
        if resolve_material is not None:
            try:
                mat = resolve_material(material_name)
            except (TimeoutError,):
                raise
            except Exception:  # noqa: BLE001
                unevaluated.append(
                    SubjectMessage(f"geometry entry with material {material_name!r}: the "
                    f"material could not be resolved, so its conductivity is "
                    f"unknown", (owner,)))
                return False
            if _is_tracer(getattr(mat, "sigma", None)):
                unevaluated.append(
                    SubjectMessage(f"geometry entry with material {material_name!r}: sigma is "
                    f"not a concrete number (traced design variable), so PEC "
                    f"promotion cannot be decided host-side", (owner,)))
                return False
        return assembled_as_pec(_resolver, _NS(material_name=material_name))

    def _bounds(shape, what: str):
        lo = getattr(shape, "corner_lo", None)
        hi = getattr(shape, "corner_hi", None)
        if lo is not None and hi is not None:
            return lo, hi
        bbox = getattr(shape, "bounding_box", None)
        if bbox is None:
            unevaluated.append(
                SubjectMessage(f"{what} ({type(shape).__name__}): no corner_lo/corner_hi "
                f"and no bounding_box(), so it cannot be placed on the line", (owner,)))
            return None, None
        try:
            lo, hi = bbox()
        except (TimeoutError,):
            raise
        except Exception as exc:  # noqa: BLE001
            unevaluated.append(
                SubjectMessage(f"{what} ({type(shape).__name__}): bounding_box() raised "
                f"{type(exc).__name__}, so it cannot be placed on the line", (owner,)))
            return None, None
        return lo, hi

    candidates: list = []
    for _gi, ge in enumerate(geometry):
        owner = ge
        shape = getattr(ge, "shape", None)
        mat = getattr(ge, "material_name", "")
        if shape is None or not _is_conductor(mat):
            continue
        candidates.append((shape, f"conductor '{mat}'",
                           not isinstance(shape, _Box), ge))
    for _ti, tc in enumerate(thin_conductors or ()):
        tshape = getattr(tc, "shape", None)
        if tshape is None:
            continue
        candidates.append((tshape, f"thin_conductor[{_ti}]",
                           not isinstance(tshape, _Box), tc))

    for shape, _what, _from_bbox, owner in candidates:
        lo, hi = _bounds(shape, _what)
        if lo is None or hi is None:
            continue
        try:
            lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
            valid_bounds = (lo.shape == hi.shape == (3,)
                            and np.isfinite(lo).all() and np.isfinite(hi).all()
                            and np.all(hi >= lo))
        except (TypeError, ValueError):
            valid_bounds = False
        if not valid_bounds:
            unevaluated.append(
                SubjectMessage(f"{_what} ({type(shape).__name__}): bounds are not finite, "
                "ordered three-dimensional coordinates", (owner,)))
            continue
        box_x_lo, box_x_hi = float(lo[_ip]), float(hi[_ip])
        box_y_lo, box_y_hi = float(lo[_iw]), float(hi[_iw])
        whole_lo, whole_hi = box_y_lo, box_y_hi
        tie = 1e-6 * width_cell
        if half is not None and box_y_lo - tie <= y_feed <= box_y_hi + tie:
            reach = box_y_hi - y_feed if half == "lo" else y_feed - box_y_lo
            whole_lo, whole_hi = y_feed - reach, y_feed + reach
        box_y_extent = whole_hi - whole_lo
        if (
            abs(box_y_extent - w_trace) <= width_cell
            and whole_lo - width_cell <= y_feed <= whole_hi + width_cell
            and box_x_lo - dx <= x_feed <= box_x_hi + dx
        ):
            continue
        if ground_plane is not None:
            if float(hi[_in]) <= ground_plane + 0.5 * (
                    dx if ground_cell is None else ground_cell):
                continue
        elif box_y_extent >= 0.8 * domain_y:
            continue
        shifts = (0.,) if width_period is None else (-width_period, 0., width_period)
        gap = min(max(box_y_lo + shift - (y_feed + w_trace / 2),
                      (y_feed - w_trace / 2) - box_y_hi - shift) for shift in shifts)
        if h_sub is not None and gap > MSL_NEIGHBOUR_GAP_H_SUB * h_sub + tie:
            continue
        if sign > 0:
            if box_x_lo > x_probe:
                d = box_x_lo - x_probe
            elif box_x_hi < x_probe:
                continue
            else:
                d = box_x_lo - x_probe if signed_front_distance else 0.0
        else:
            if box_x_hi < x_probe:
                d = x_probe - box_x_hi
            elif box_x_lo > x_probe:
                continue
            else:
                d = x_probe - box_x_hi if signed_front_distance else 0.0
        if d < nearest_d:
            nearest_d = d
            _how = " (bounding box)" if _from_bbox else ""
            nearest_label = SubjectMessage(msl_text(
                "reflector_bounds",
                owner=_what,
                kind=_how,
                propagation_axis=_prop_ax,
                width_axis=_width_ax,
                reflector_lo_m=box_x_lo,
                reflector_hi_m=box_x_hi,
                reflector_width_lo_m=box_y_lo,
                reflector_width_hi_m=box_y_hi,
            ), (owner,))

    return nearest_d, nearest_label, unevaluated
