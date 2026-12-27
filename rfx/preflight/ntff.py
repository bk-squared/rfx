"""Near-to-far-field preflight.

The NTFF checks cover declared PEC overlap, the lambda/4 near-field gap,
an electrically small ground plane, a body that reaches beyond the box, and an
NTFF box crossing into an absorber.
``tests/locks/test_preflight_split_snapshot.py`` pins the advisory text,
including the ``ntff_absorber_overlap`` fixture.

Run duration is judged by the measured energy ring-down witness,
``Result.settling_db``, against the -40 dB bar. A cubic-cell CFL estimate
from ``dx`` is not the actual ``grid.dt`` on rectangular or non-uniform
meshes, and a fixed count of ten periods has no calibration here.

Import contract, inherited from ``rfx.api._preflight``: import ONLY external
``rfx.*`` / stdlib / jax / numpy, never ``rfx.api`` -- that keeps
``rfx/api/__init__.py`` the sole composition point and the import graph
acyclic. This module moves no module-level name.

Two edges leave this module and both are attribute lookups on the composed
``Simulation``, so neither costs an import: ``_validate_ntff_inverse_design``
calls ``self._campaign_ctx`` (realization, still in the facade) and
``self._validate_ntff_small_ground_plane`` (intra-module). Its one
cross-family module-global read, ``_absorber_boundary_for_axis``, is
imported from ``rfx.preflight._common``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rfx._traced_inputs import declared_as_pec
from rfx.preflight._not_judged import is_tracer_error, not_judged

from rfx.preflight._subjects import finding_subjects

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.grid import C0

from rfx.preflight._common import (
    _absorber_boundary_for_axis,
    PreflightConfigError,
    PreflightWarning,
)


def _ntff_frequency_array(freqs):
    """Promote integer Hz only when the inferred JAX dtype would overflow."""
    if jax.config.x64_enabled:
        return jnp.asarray(freqs)
    values: Iterable[int]
    if isinstance(freqs, np.ndarray) and freqs.dtype.kind in "iu" and freqs.size:
        dtype = jnp.result_type(freqs)
        values = (int(freqs.min()), int(freqs.max()))
    elif isinstance(freqs, Sequence) and len(freqs):
        dtype = jnp.result_type(*freqs)
        values = (int(f) for f in freqs if isinstance(f, (int, np.integer)))
    else:
        return jnp.asarray(freqs)
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        if any(not limits.min <= value <= limits.max for value in values):
            return jnp.asarray(freqs, dtype=float)
    return jnp.asarray(freqs)


def _spans_period(self, axis, lo, hi) -> bool:
    """True where ``[lo, hi]`` covers a whole period of a periodic axis."""
    length = float(self._domain[axis])
    return "xyz"[axis] in (self._periodic_axes or "") and lo <= 1e-9 * length and hi >= length * (1 - 1e-9)


def _warn_cell_cut(self, corner_lo, corner_hi, bboxes, points) -> None:
    """A box inside a periodic cell leaves out what lies past it along the periodic axes."""
    import warnings as _w

    for axis in range(3):
        if "xyz"[axis] not in (self._periodic_axes or "") or _spans_period(
                self, axis, corner_lo[axis], corner_hi[axis]):
            continue
        tol = 1e-9 * float(self._domain[axis])
        outside = [(name, owner) for name, lo, hi, owner in
                   bboxes + [(f"{name} at {pos}", pos, pos, owner) for name, pos, owner in points]
                   if lo[axis] < corner_lo[axis] - tol or hi[axis] > corner_hi[axis] + tol]
        if not outside:
            continue
        name = "xyz"[axis]
        _w.warn(
            PreflightWarning(
                f"The NTFF box ends inside the periodic cell along {name}, and "
                + ", ".join(f"'{label}'" for label, _ in outside)
                + " reaches past it. What lies outside the box is missing from the far field and from "
                f"the radiated power of the cell. Span the whole period along {name}: corner 0 to "
                f"{float(self._domain[axis]):.6g} m.",
                **finding_subjects(self, objects=("ntff", *(owner for _, owner in outside)),
                                   region=(corner_lo, corner_hi)),
                code="ntff_cell_cut",
                source="_validate_ntff_inverse_design",
            ),
            stacklevel=4,
        )


def _fills_space(spec) -> bool:
    """True when a body of this material differs from vacuum."""
    if spec.debye_poles or spec.lorentz_poles or is_tracer(spec.chi3) or spec.chi3 != 0:
        return True
    return any(is_tracer(value) or value != vacuum for value, vacuum in (
        (spec.eps_r, 1.0), (spec.mu_r, 1.0), (spec.sigma, 0.0)))


def _warn_ntff_body_outside(self, bodies, corner_lo, corner_hi) -> None:
    """CHECK 5: the transform reads everything outside the box as vacuum; :func:`_warn_cell_cut` judges periodic axes."""
    import warnings as _w

    margin = 0.5 * float(self._dx if self._dx is not None else C0 / self._freq_max / 20.0)
    for name, c1, c2, entry in bodies:
        try:
            if not _fills_space(self._resolve_material(name)):
                continue
        except KeyError:
            continue
        passed = [f"{'xyz'[a]}_{side}" for a in range(3) if "xyz"[a] not in (self._periodic_axes or "") for side, out in (
            ("lo", c1[a] < corner_lo[a] - margin), ("hi", c2[a] > corner_hi[a] + margin)) if out]
        if not passed:
            continue
        _w.warn(
            PreflightWarning(
                f"'{name}' reaches beyond the far-field box at {', '.join(passed)}. The "
                f"transform reads everything outside the box as vacuum, so the pattern, the "
                f"directivity and the gain depend on where the box stands. End the body "
                f"inside the box, or widen the box until it holds the whole body.",
                **finding_subjects(self, objects=("ntff", entry), region=(corner_lo, corner_hi)),
                code="ntff_body_outside",
                source="_validate_ntff_inverse_design",
            ),
            stacklevel=4,
        )


def _validate_ntff_inverse_design(
    self, *, include_pec_overlap_error: bool = True,
) -> None:
    """NTFF checks: PEC overlap (error) and λ/4 gap (warn).

    CHECK 2: NTFF face plane strictly intersecting a PEC bbox
    (hard error; skipped when ``include_pec_overlap_error=False`` —
    the ``run()`` advisory tier).
    CHECK 3: NTFF face closer than λ/4 to any geometry or port/source.
    Passive DFT probes are NOT counted: they read field state without
    perturbing it, so a probe on a box face is a measurement choice,
    not a radiating/scattering culprit.
    CHECK 4: source backed by a PEC sheet under ~1λ across
    (warning-severity advisory; both tiers) — the far-field
    pattern will be shaped by ground-plane edge diffraction. Expected
    physics, not a solver defect; the advisory exists so a resonance
    fixture is not mistaken for a pattern fixture.
    CHECK 5: a body of any material reaches beyond the box (warning; both tiers).
    """
    import warnings as _w

    if self._ntff is None:
        return

    corner_lo, corner_hi, freqs = self._ntff
    faces = []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        tang = ((corner_lo[other[0]], corner_hi[other[0]]),
                (corner_lo[other[1]], corner_hi[other[1]]))
        if _spans_period(self, axis, corner_lo[axis], corner_hi[axis]):
            continue
        faces.append(("lo", axis, corner_lo[axis], tang))
        faces.append(("hi", axis, corner_hi[axis], tang))

    try:
        has_pec_geom = any(
            declared_as_pec(self._resolve_material(e.material_name).sigma, self._PEC_SIGMA_THRESHOLD, e.material_name)
            for e in self._geometry)
    except KeyError:
        has_pec_geom = False
    realized_entries = []
    if include_pec_overlap_error and (
            has_pec_geom or getattr(self, "_thin_conductors", None)):
        ctx = self._campaign_ctx()
        if ctx.error is None:
            shape = tuple(ctx.grid.shape)
            for e in ctx.interior_pec_entries():
                if e.kind == "wire" or e.lo is None:
                    continue
                walls = []
                for a in range(3):
                    planes = e.wall_planes(a, ctx.periodic, shape)
                    if not planes:
                        walls = None
                        break
                    nodes = ctx.nodes[a]
                    walls.append((float(nodes[min(planes)]),
                                  float(nodes[max(planes)]),
                                  ctx.local_spacing(a, float(nodes[min(planes)]))))
                if walls is not None:
                    realized_entries.append((e, walls))
        else:
            for e in ctx.entry_realizations():
                if e.kind in ("wire", "lossy") or e.lo is None:
                    continue
                realized_entries.append((e, [
                    (float(e.lo[a]), float(e.hi[a]), 0.0)
                    for a in range(3)]))
    for side, axis, coord, tang in faces:
        for e, walls in realized_entries:
            w_lo, w_hi, d_loc = walls[axis]
            from rfx._internal._grid_metric import node_tie_tol
            tol = node_tie_tol(coord, d_loc)
            if not (w_lo - tol <= coord <= w_hi + tol):
                continue
            other = [a for a in range(3) if a != axis]
            overlap = True
            for idx, (tlo, thi) in zip(other, tang):
                if e.hi[idx] <= tlo or e.lo[idx] >= thi:
                    overlap = False
                    break
            if overlap:
                raise PreflightConfigError(
                    f"NTFF face {'xyz'[axis]}_{side} at {coord*1e3:.2f}mm "
                    f"lies on or inside PEC {e.label} '{e.name}' "
                    f"(realized as a {e.kind}: {'xyz'[axis]} walls at "
                    f"[{w_lo*1e3:.3f}, {w_hi*1e3:.3f}] mm; declared "
                    f"bbox {tuple(e.lo)}–{tuple(e.hi)}). NTFF box must "
                    f"enclose all radiators with no conductor surface "
                    f"on or crossing any face. "
                    + (f"Metal runs through the periodic {'xyz'[axis]} faces: span the whole period, corner 0 to "
                       f"{float(self._domain[axis]):.6g} m."
                       if "xyz"[axis] in (self._periodic_axes or "") else "Shrink or move the NTFF box."),
                    **finding_subjects(self, objects=("ntff", e), region=(corner_lo, corner_hi)),
                    code="ntff_pec_overlap",
                    source="_validate_ntff_inverse_design",
                )

    arr = None if freqs is None else _ntff_frequency_array(freqs)
    if freqs is None or is_tracer(arr) or arr.size == 0:
        f_max = float(self._freq_max)
    else:
        f_max = float(jnp.max(arr))
    lam_min = C0 / max(f_max, 1.0)
    gap_thresh = lam_min / 4.0
    huygens_thresh = lam_min / 2.0

    bboxes: list[tuple[str, tuple, tuple, object]] = []
    for entry in self._geometry:
        try:
            c1, c2 = entry.shape.bounding_box()
            bboxes.append((entry.material_name, c1, c2, entry))
        except (NotImplementedError, TypeError, AttributeError) as _traced_exc:
            if is_tracer_error(_traced_exc):
                not_judged(None, "_validate_ntff_inverse_design")
            continue
    _warn_ntff_body_outside(self, bboxes, corner_lo, corner_hi)
    from rfx.materials.thin_conductor import sheet_bounds as _sheet_bounds
    for _ti, tc in enumerate(getattr(self, "_thin_conductors", ())):
        if not getattr(tc, "is_pec", False):
            continue
        try:
            c1, c2 = _sheet_bounds(tc.shape)
        except (NotImplementedError, TypeError, AttributeError) as _traced_exc:
            if is_tracer_error(_traced_exc):
                not_judged(None, "_validate_ntff_inverse_design")
            continue
        if c1 is None or c2 is None:
            continue
        bboxes.append((f"thin_conductor[{_ti}]", tuple(c1), tuple(c2), tc))
    points: list[tuple[str, tuple, object]] = []
    for pe in self._ports:
        points.append(("port/source", tuple(pe.position), pe))
    _warn_cell_cut(self, corner_lo, corner_hi, bboxes, points)

    for side, axis, coord, tang in faces:
        if "xyz"[axis] in (self._periodic_axes or ""):
            continue
        other = [a for a in range(3) if a != axis]
        min_gap = float("inf")
        culprit = None
        for name, c1, c2, owner in bboxes:
            overlap = True
            for idx, (tlo, thi) in zip(other, tang):
                if c2[idx] <= tlo or c1[idx] >= thi:
                    overlap = False
                    break
            if not overlap:
                continue
            if coord <= c1[axis]:
                d = c1[axis] - coord
            elif coord >= c2[axis]:
                d = coord - c2[axis]
            else:
                d = 0.0
                continue
            if d < min_gap:
                min_gap, culprit = d, f"geometry '{name}'"
                culprit_object = owner
        for name, pos, owner in points:
            in_tang = all(
                tang[i][0] <= pos[other[i]] <= tang[i][1] for i in range(2)
            )
            if not in_tang:
                continue
            d = abs(coord - pos[axis])
            if d < min_gap:
                min_gap, culprit = d, f"{name} at {pos}"
                culprit_object = owner

        if culprit is not None and min_gap < gap_thresh:
            _w.warn(
                PreflightWarning(
                    f"NTFF face {'xyz'[axis]}_{side} is {min_gap*1e3:.2f}mm "
                    f"from {culprit} — below λ/4 = {gap_thresh*1e3:.2f}mm at "
                    f"f_max={f_max/1e9:.2f}GHz. NTFF will integrate reactive "
                    f"near-field; directivity / pattern likely corrupted. "
                    f"Move NTFF box ≥ λ/2 from any radiating/scattering "
                    f"structure (Huygens-equivalence rule).",
                    **finding_subjects(self, objects=("ntff", culprit_object), region=(corner_lo, corner_hi)),
                    code="ntff_near_field",
                    source="_validate_ntff_inverse_design",
                ),
                stacklevel=3,
            )
        elif culprit is not None and min_gap < huygens_thresh:
            _w.warn(
                PreflightWarning(
                    f"NTFF face {'xyz'[axis]}_{side} is {min_gap*1e3:.2f}mm "
                    f"from {culprit} — below λ/2 = {huygens_thresh*1e3:.2f}mm "
                    f"at f_max={f_max/1e9:.2f}GHz. Close to reactive near-"
                    f"field; far-field pattern accuracy may degrade. Move "
                    f"NTFF box ≥ λ/2 from radiating/scattering structures.",
                    **finding_subjects(self, objects=("ntff", culprit_object), region=(corner_lo, corner_hi)),
                    code="ntff_near_field",
                    source="_validate_ntff_inverse_design",
                ),
                stacklevel=3,
            )

    self._validate_ntff_small_ground_plane(f_max, lam_min)

def _validate_ntff_small_ground_plane(
    self, f_max: float, lam: float,
) -> None:
    """CHECK 4: finite PEC sheet backing a radiator that is
    under ~1λ across → edge-diffraction-shaped far-field pattern.

    Background: a 0.48λ × 0.44λ ground plane produces a pattern dominated
    by ground-plane edge diffraction (broadside dip, off-axis side peaks)
    — correct physics for that geometry, but a trap when the fixture was
    built for resonance/impedance work and its pattern is then read as a
    solver defect. The advisory names the mechanism up front.

    Predicate (warning-severity, fires at most ONCE per preflight):
    - a PEC geometry entry is sheet-like: thin-axis extent
      ``t <= max(λ/20, L_small/10)`` with both lateral extents >= λ/8;
    - a radiator backs it: an ``add_source()`` / lumped-wire
      ``add_port()`` entry sits laterally inside the sheet footprint and
      within half a wavelength of the sheet along the thin axis
      (image-theory coupling zone);
    - among qualifying sheets only the LARGEST footprint is judged — in a
      patch stack that is the ground plane, never the (intentionally
      sub-wavelength) resonant patch element itself;
    - fire iff that sheet's smaller lateral extent < 1λ at the highest
      requested NTFF frequency (sub-wavelength across the whole
      requested pattern band — the conservative direction).

    λ is evaluated at ``f_max`` of the NTFF frequencies: if the sheet is
    sub-wavelength even at the shortest requested wavelength, every bin
    of the requested pattern carries the edge-diffraction shaping.

    TFSF and MSL/waveguide/coax excitations are not counted as radiators
    here (same scope as the CHECK 3 point list): a sub-wavelength PEC
    plate as a scattering target is a legitimate RCS fixture, not a
    ground-plane misuse.
    """
    import warnings as _w

    ports = [tuple(pe.position) for pe in self._ports]
    if not ports:
        return

    best = None
    from rfx.materials.thin_conductor import sheet_bounds as _sheet_bounds
    from rfx.model.materials import assembled_as_pec
    candidates = []
    for entry in self._geometry:
        if not assembled_as_pec(self, entry):
            continue
        try:
            c1, c2 = entry.shape.bounding_box()
        except (NotImplementedError, TypeError, AttributeError) as _traced_exc:
            if is_tracer_error(_traced_exc):
                not_judged(None, "_validate_ntff_inverse_design")
            continue
        candidates.append((c1, c2, entry))
    for tc in getattr(self, "_thin_conductors", ()):
        if not getattr(tc, "is_pec", False):
            continue
        try:
            c1, c2 = _sheet_bounds(tc.shape)
        except (NotImplementedError, TypeError, AttributeError) as _traced_exc:
            if is_tracer_error(_traced_exc):
                not_judged(None, "_validate_ntff_inverse_design")
            continue
        if c1 is None or c2 is None:
            continue
        candidates.append((tuple(c1), tuple(c2), tc))
    for c1, c2, owner in candidates:
        ext = [c2[a] - c1[a] for a in range(3)]
        thin = min(range(3), key=lambda a: ext[a])
        lat = [a for a in range(3) if a != thin]
        ended = [ext[a] for a in lat if not _spans_period(self, a, c1[a], c2[a])]
        if not ended:
            continue
        l_small = min(ended)
        l_big = max(ext[lat[0]], ext[lat[1]])
        if ext[thin] > max(lam / 20.0, l_small / 10.0):
            continue
        if l_small < lam / 8.0:
            continue
        backed = False
        for pos in ports:
            if not all(c1[a] <= pos[a] <= c2[a] for a in lat):
                continue
            d = max(c1[thin] - pos[thin], pos[thin] - c2[thin], 0.0)
            if d <= lam / 2.0:
                backed = True
                break
        if not backed:
            continue
        area = ext[lat[0]] * ext[lat[1]]
        if best is None or area > best[0]:
            best = (area, l_small, l_big, c1, c2)
            best_object = owner

    if best is None:
        return
    _, l_small, l_big, c1, c2 = best
    if l_small >= lam:
        return

    _w.warn(
        PreflightWarning(
            f"Far-field pattern advisory: the PEC sheet backing a source "
            f"(bbox ({c1[0]*1e3:.1f}, {c1[1]*1e3:.1f}, {c1[2]*1e3:.1f})"
            f"–({c2[0]*1e3:.1f}, {c2[1]*1e3:.1f}, {c2[2]*1e3:.1f}) mm) "
            f"spans {l_big*1e3:.1f}mm × {l_small*1e3:.1f}mm = "
            f"{l_big/lam:.2f}λ × {l_small/lam:.2f}λ at "
            f"f_max={f_max/1e9:.2f}GHz — a ground plane under ~1λ "
            f"across. Expect the radiation pattern to be shaped by "
            f"ground-plane edge diffraction (broadside dip, off-axis "
            f"side peaks). This is expected physics, not a solver "
            f"defect, and the fixture stays fine for resonance / "
            f"impedance work. For a clean broadside pattern enlarge the "
            f"ground plane to at least ~1.4λ; if the small ground plane "
            f"is intentional, interpret the pattern accordingly.",
            **finding_subjects(self, objects=("ntff", best_object)),
            code="ntff_small_ground_plane",
            source="_validate_ntff_small_ground_plane",
        ),
        stacklevel=4,
    )


def _validate_cfg_ntff_absorber_overlap(
    self,
    _w,
    cpml_thickness: float,
    cpml_thick_lo: list[float],
    cpml_thick_hi: list[float],
) -> None:
    """P1.4: NTFF box overlap with absorber.

    uses :func:`_absorber_boundary_for_axis` — the CPML
    pad is EXTERIOR to ``[0, domain_extent]`` (see that helper), so an
    NTFF corner is only in the absorber when it is genuinely outside
    the requested domain, not merely within ``ct_{lo,hi}`` of an edge.
    """
    if self._ntff is not None and cpml_thickness > 0:
        corner_lo, corner_hi, _ = self._ntff
        for ax in range(3):
            domain_ext = self._domain[ax] if ax < len(self._domain) else self._domain[-1]
            ax_i = min(ax, 2)
            ct_lo = cpml_thick_lo[ax_i]
            ct_hi = cpml_thick_hi[ax_i]
            lo_b, hi_b = _absorber_boundary_for_axis(domain_ext, ct_lo, ct_hi)
            if (lo_b is not None and corner_lo[ax] < lo_b) or (
                hi_b is not None and corner_hi[ax] > hi_b
            ):
                _w.warn(
                    PreflightWarning(
                        f"NTFF box extends into CPML region along "
                        f"{'xyz'[ax]}-axis. Far-field results will be "
                        f"corrupted. Shrink NTFF box to interior.",
                        **finding_subjects(self, objects=("ntff",), region=(corner_lo, corner_hi)),
                        code="absorber_overlap",
                        source="_validate_cfg_ntff_absorber_overlap",
                    ),
                    stacklevel=3,
                )
                break



_validate_ntff_inverse_design.__qualname__ = (
    "_PreflightMixin._validate_ntff_inverse_design"
)
_validate_ntff_small_ground_plane.__qualname__ = (
    "_PreflightMixin._validate_ntff_small_ground_plane"
)
_validate_cfg_ntff_absorber_overlap.__qualname__ = (
    "_PreflightMixin._validate_cfg_ntff_absorber_overlap"
)
