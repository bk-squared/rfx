"""Reference-plane port waves for the lumped/wire S-matrix path.

The default S of a lumped or wire port is referred to the port itself and to
its declared resistance. This module measures port waves at reference planes
on the line instead, referred to the line impedance, for the whole
opted S-matrix block when at least two ports opt in. On a uniform line
``(|f|^2 - |b|^2)/Re(Zc)`` agreed with the flux through a closed box within
1.2 % at all 9 bins.

Method (conventions anchored by that closed-box flux measurement):

* Plane V = vertical-E GAP line integral at an integer Yee plane N cells
  outboard (into the DUT) along the line axis — over the port's
  component-axis edges that no metal shorts at the plane column.
* Plane I = average of the two adjacent Ampere loops around the signal
  trace at the half-planes (plane -/+ dx/2), centring I on the V plane
  (2nd-order de-stagger).  Loop legs sit half a cell outside the outermost
  nodes of the trace (right-hand rule: positive current along the
  +line-axis direction).  Of the conductors at the two ends of the gap the
  return is the one that reaches the outside of the cross-section, or the
  wider one where neither does; V keeps the polarity of the port, so the
  current of a trace at the lower end is reversed.
* The shared DFT kernel stamps H-derived current at the Yee half-step,
  applying ``exp(+j*omega*dt/2)`` relative to E exactly once.  Comparator anchor: this
  collapses the receive-cell Ohm-law phase from +0.008..+0.018 to ~0
  (measured).
* Line impedance and propagation constant from the line's own discrete mode,
  solved on the realized section at the near plane
  (``rfx.measurement.wire_line``), so S does not depend on the standing wave
  at the planes. The two planes then only check the line: the waves of the
  near one, carried to the far one, must be the waves there.
* Where the section has no such solve (its reason is in a warning) or a
  frequency has no mode: forward/backward split with a MEASURED two-plane line-invariant
  ``Zc^2 = (V1^2 - V2^2)/(I1^2 - I2^2)`` (exact for any load on a uniform
  line; measured 47.9-48.6 ohm on the canonical thru — never assume the
  port's nominal 50 ohm).  The opt-in therefore registers TWO planes per
  port: the reference plane at N cells outboard and a second plane at 2N
  cells outboard. For a total reflection it is 0/0 where the middle of the
  planes is a whole number of quarter wavelengths from the load. De-embedding
  to the port plane is phase-only there, with MEASURED beta from the
  same two planes (slow-wave beta/(w/c) = 1.048-1.061 measured on the
  canonical thru — far above numerical-dispersion class, so an analytic
  beta would be wrong).  Magnitude-neutral by construction.
* Opted block: ``S = B A^-1`` over all opted drive passes, with incoming
  and outgoing plane waves de-embedded and normalized by ``sqrt(Re Zc)``.
  This removes the far termination's echo from the diagonal. Entries
  outside the opted block retain the legacy per-cell conventions.

The scan-side DFT accumulators mirror the coax plane-V/I machinery class
(``extract_coaxial_plane_vi_from_dft`` and the wire/lumped
``*_sparam_accs`` carry channels in ``rfx.simulation``): static geometry is
precomputed here into :class:`WireRefPlaneSpec`, and the production
``jax.lax.scan`` body accumulates the rect-DFT phasors inline (same
DFT kernel as the port-cell accumulators).

``_BETA_WRAP_GUARD_FRACTION`` is a chosen safety margin below pi, where the
two-plane phase ``|beta|*N*dx`` is exactly ambiguous, and is not a measured
constant. It applies to the measured line only.

``_PLANES_APART`` lies between the misses measured with a board or gap of 2
cells: 2.0 to 4.3 % at N=3, at most 0.93 % at N=10 and 0.77 % at N=14. The error of S11 of a
short was 1.3 to 3 times the miss.
"""

from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning
import warnings
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from rfx.measurement.phasors import exp_j

_COMP_AXIS = {"ex": 0, "ey": 1, "ez": 2}
_H_OF_AXIS = {0: "hx", 1: "hy", 2: "hz"}
_AXIS_OF_NAME = {"x": 0, "y": 1, "z": 2}

_ZC_IM_RE_WARN_RATIO = 0.03

_BETA_WRAP_GUARD_FRACTION = 0.9

_PLANES_APART = 0.01


class WireRefPlaneSpec(NamedTuple):
    """Static reference-plane V/I DFT spec for the compiled scan.

    One spec per (port, plane slot); an opted port registers TWO
    (``plane_slot`` 0 at ``n_cells_outboard = N`` and slot 1 at ``2N``).
    All index fields are Python ints (static under ``jax.jit``);
    ``freqs`` is the DFT frequency array.

    ``outboard_sign`` is +1 when the DUT lies toward +``line_axis`` from the
    port and -1 when it lies toward -``line_axis``.
    """

    port_index: int
    plane_slot: int
    n_cells_outboard: int
    outboard_sign: int
    line_axis: int
    plane_index: int
    e_component: str
    comp_axis: int
    e_lo: int
    e_hi: int
    third_index: int
    hu_component: str
    hv_component: str
    u_axis: int
    v_axis: int
    u_lo_leg: int
    u_hi_leg: int
    v_lo_leg: int
    v_hi_leg: int
    u_span_lo: int
    u_span_hi: int
    v_span_lo: int
    v_span_hi: int
    freqs: object
    impedance: float
    current_sign: int = 1


def _tri(by_axis: dict) -> tuple:
    """Assemble an (i, j, k) index tuple from an {axis: index-or-slice} map."""
    return (by_axis[0], by_axis[1], by_axis[2])


class _Section(NamedTuple):
    """Conductors of one cross-section: a label for each node (0 for none) and the labels that reach the outside."""
    label: np.ndarray
    outside: frozenset


def _plane_section(edges, plane, axes, periodic):
    """The conductors that the metal ``edges`` form on node ``plane`` of the line axis ``axes[0]``.

    Two nodes belong to one conductor where a metal edge of the plane joins them. A node that only edges along the
    line touch, as on a thin wire, is a conductor of its own.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    line, *across = axes
    order = (line, *across)
    on = [np.transpose(np.asarray(edges[c], dtype=bool), order) for c in order]
    shape = on[0].shape[1:]
    node = np.arange(shape[0] * shape[1]).reshape(shape)
    metal = on[0][plane] | on[0][plane - 1]
    pairs = []
    for axis, edge in enumerate((on[1][plane], on[2][plane])):
        edge = edge.copy()
        if not periodic[across[axis]]:
            edge[(slice(None),) * axis + (-1,)] = False
        pairs.append((node[edge], np.roll(node, -1, axis=axis)[edge]))
        metal = metal | edge | np.roll(edge, 1, axis=axis)
    start, end = (np.concatenate(side) for side in zip(*pairs))
    _, label = connected_components(coo_matrix((np.ones(start.size), (start, end)), shape=(node.size,) * 2))
    label = np.where(metal, label.reshape(shape) + 1, 0)
    outside = set()
    for axis in range(2):
        rows = np.moveaxis(label, axis, 0)
        if periodic[across[axis]]:
            outside |= {int(n) for n in np.unique(label) if (rows == n).any(axis=1).all()}
        else:
            outside |= {int(n) for n in np.unique(rows[[0, -1]])}
    return _Section(label, frozenset(outside - {0}))


def _signal_box(section, low, high, third, *, gap_is_u):
    """``((u0, u1, v0, v1), current sign)``: the end nodes of the signal conductor at one end of the gap low..high.

    The other end is the return: the conductor that reaches the outside of the cross-section or, where neither
    does, the wider one.
    """
    def named(index):
        return int(section.label[(index, third) if gap_is_u else (third, index)])

    def box(name):
        u, v = np.nonzero(section.label == name)
        return int(u.min()), int(u.max()), int(v.min()), int(v.max())

    def width(name):
        found = box(name)
        return found[3] - found[2] if gap_is_u else found[1] - found[0]

    lower, upper = named(low), named(high)
    if not section.label.any():
        raise ValueError(
            "reference_plane_cells: no conductor found in the reference-plane cross-section — the plane V/I method "
            "needs a signal conductor and its return at the plane. Check the port direction and N.")
    if not lower and not upper:
        at = np.argwhere(section.label)
        seed = (high, third) if gap_is_u else (third, high)
        upper = int(section.label[tuple(at[np.argmin(((at - seed) ** 2).sum(axis=1))])])
    if lower and lower == upper:
        raise ValueError(
            "reference_plane_cells: both ends of the port's gap stand on one conductor in the reference-plane "
            "cross-section, so there is no signal conductor with a return. Move the port, or reduce N.")
    if not lower or not upper:
        below = not upper
    elif (lower in section.outside) != (upper in section.outside):
        below = upper in section.outside
    else:
        below = width(lower) < width(upper)
    signal, other = (lower, upper) if below else (upper, lower)
    if not other and signal in section.outside:
        raise ValueError(
            "reference_plane_cells: no conductor found in the reference-plane cross-section that can carry the "
            "signal — the only metal at the port's gap there reaches the edge of the domain, so it is the return. "
            "Check the port direction and N.")
    return box(signal), -1 if below else 1


def build_wire_refplane_specs(
    *,
    grid,
    port_cells,
    e_component: str,
    impedance: float,
    direction: str,
    n_cells: int,
    freqs,
    port_index: int,
    edges,
    periodic=(False, False, False),
) -> tuple:
    """Build the two per-port :class:`WireRefPlaneSpec` entries.

    Parameters
    ----------
    grid : Grid
    port_cells : list of (i, j, k)
        The wire port's rasterized cells (``_wire_port_cells`` output).
    e_component : str
        Port E component.
    direction : str
        The port's OUTWARD-normal direction ("+x"/"-x"/"+y"/"-y" —
        ``add_port`` semantics).  The reference planes go the OPPOSITE
        way (into the DUT along the line axis).
    n_cells : int
        N — the reference-plane offset in cells; the second (Zc) plane
        registers at 2N.
    edges : (ex, ey, ez) arrays of bool
        Every edge that conducts: drawn PEC, the metal walls of the domain and
        the surface-impedance sheets (``rfx.measurement.port_span.conducting_edges``),
        before the port clears its own.
    periodic : (bool, bool, bool)

    Returns
    -------
    (WireRefPlaneSpec, WireRefPlaneSpec)
        Plane slot 0 (N cells outboard) and slot 1 (2N cells outboard).

    Raises
    ------
    ValueError
        On geometry that cannot support the method: plane out of bounds,
        no signal conductor at a plane, or a NON-uniform line (its extents
        at the two planes differ — the two-plane Zc invariant requires a
        uniform line between them).
    """
    if direction is None or direction not in ("+x", "-x", "+y", "-y"):
        raise ValueError(
            "reference_plane_cells requires an explicit port "
            f"direction ('+x'/'-x'/'+y'/'-y'), got {direction!r}")
    n_cells = int(n_cells)
    if n_cells < 1:
        raise ValueError(f"reference_plane_cells must be >= 1, got {n_cells}")

    line_axis = _AXIS_OF_NAME[direction[1]]
    outboard_sign = -1 if direction[0] == "+" else +1
    comp_axis = _COMP_AXIS[e_component]
    if comp_axis == line_axis:
        raise ValueError(
            f"reference_plane_cells: port component {e_component!r} lies "
            f"along the line axis {direction!r} — the gap-V line integral "
            "must be transverse to the line.")
    third_axis = 3 - line_axis - comp_axis

    cells = [tuple(int(x) for x in c) for c in port_cells]
    if not cells:
        raise ValueError("reference_plane_cells: empty wire port cell list")
    i_port = cells[0][line_axis]
    third_index = cells[0][third_axis]
    comp_ids = sorted(c[comp_axis] for c in cells)
    e_lo, e_hi = comp_ids[0], comp_ids[-1] + 1

    u_axis = (line_axis + 1) % 3
    v_axis = (line_axis + 2) % 3
    hu_component = _H_OF_AXIS[u_axis]
    hv_component = _H_OF_AXIS[v_axis]

    shorted = np.asarray(edges[comp_axis], dtype=bool)
    shape = shorted.shape

    specs = []
    bboxes = []
    for slot, off in enumerate((n_cells, 2 * n_cells)):
        plane_index = i_port + outboard_sign * off
        if not (1 <= plane_index < shape[line_axis]):
            raise ValueError(
                f"reference_plane_cells: plane {slot} (index {plane_index} "
                f"along axis {line_axis}) is outside the grid "
                f"(n={shape[line_axis]}; the dual Ampere loops need "
                "plane_index-1 >= 0). Reduce N or move the port.")
        column = {line_axis: plane_index, third_axis: third_index}
        gap = [c for c in range(e_lo, e_hi)
               if not shorted[_tri({**column, comp_axis: c})]]
        if not gap:
            raise ValueError(
                "reference_plane_cells: every port-extent edge at the "
                f"reference plane (index {plane_index}) is shorted by PEC — "
                "no gap for the V line integral.")
        if gap[-1] - gap[0] + 1 != len(gap):
            raise ValueError(
                "reference_plane_cells: the live gap edges at the "
                f"reference plane are not contiguous ({gap}) — the gap-V "
                "line integral is ill-defined for this geometry.")
        gap_lo, gap_hi = gap[0], gap[-1] + 1
        section = _plane_section(edges, plane_index, (line_axis, u_axis, v_axis), periodic)
        (u_lo, u_hi, v_lo, v_hi), current_sign = _signal_box(
            section, gap_lo, gap_hi % shape[comp_axis], third_index, gap_is_u=comp_axis == u_axis)
        bboxes.append((u_lo, u_hi, v_lo, v_hi, current_sign))
        u_lo_leg, u_hi_leg = u_lo - 1, u_hi
        v_lo_leg, v_hi_leg = v_lo - 1, v_hi
        u_span_lo, u_span_hi = u_lo, u_hi + 1
        v_span_lo, v_span_hi = v_lo, v_hi + 1
        nu, nv = shape[u_axis], shape[v_axis]
        last = tuple(n - (0 if periodic[a] else 1) for n, a in ((nu, u_axis), (nv, v_axis)))
        if u_lo_leg < 0 or u_hi_leg >= last[0] or v_lo_leg < 0 or v_hi_leg >= last[1]:
            raise ValueError(
                "reference_plane_cells: the Ampere loop around the trace "
                f"nodes u[{u_lo},{u_hi}] v[{v_lo},{v_hi}] leaves the grid "
                f"({nu}x{nv} transverse) — the trace touches the domain "
                "boundary or the seam of a periodic axis at the reference plane.")
        specs.append(WireRefPlaneSpec(
            port_index=int(port_index),
            plane_slot=slot,
            n_cells_outboard=off,
            outboard_sign=outboard_sign,
            line_axis=line_axis,
            plane_index=int(plane_index),
            e_component=e_component,
            comp_axis=comp_axis,
            e_lo=int(gap_lo),
            e_hi=int(gap_hi),
            third_index=int(third_index),
            hu_component=hu_component,
            hv_component=hv_component,
            u_axis=u_axis,
            v_axis=v_axis,
            u_lo_leg=int(u_lo_leg),
            u_hi_leg=int(u_hi_leg),
            v_lo_leg=int(v_lo_leg),
            v_hi_leg=int(v_hi_leg),
            u_span_lo=int(u_span_lo),
            u_span_hi=int(u_span_hi),
            v_span_lo=int(v_span_lo),
            v_span_hi=int(v_span_hi),
            freqs=freqs,
            impedance=float(impedance),
            current_sign=current_sign,
        ))
    if bboxes[0] != bboxes[1]:
        raise ValueError(
            "reference_plane_cells: the trace cross-section differs "
            f"between the two planes (bbox {bboxes[0]} at N={n_cells} vs "
            f"{bboxes[1]} at 2N={2*n_cells}) — the two-plane Zc invariant "
            "requires a UNIFORM line spanning both planes. Reduce N or "
            "move the planes onto the uniform section.")
    return tuple(specs)


def wire_refplane_step_vi(st, spec: WireRefPlaneSpec, dx):
    """Per-step (V, I_minus, I_plus) at one reference plane.

    Called inside the production scan body on the field that the step ends
    with, after the drives and the lumped elements. The reference plane
    sits >= 1 cell away from every source cell, so the drive does not
    enter the sample — this is exactly what the plane architecture
    buys over port-cell sampling.

    V = -sum(E over the gap cells) * dx (FDTD sign, potential of the
    upper end of the port relative to the lower).  I_minus / I_plus are the Ampere-loop
    line integrals around the trace at the half-planes plane -/+ dx/2;
    the caller averages them. The shared DFT kernel supplies the physical
    H timestamp before extraction.
    """
    a, u, v = spec.line_axis, spec.u_axis, spec.v_axis
    e_field = getattr(st, spec.e_component)
    e_idx = _tri({a: spec.plane_index,
                  spec.comp_axis: slice(spec.e_lo, spec.e_hi),
                  3 - a - spec.comp_axis: spec.third_index})
    v_plane = -jnp.sum(e_field[e_idx]) * dx

    hv = getattr(st, spec.hv_component)
    hu = getattr(st, spec.hu_component)
    v_span = slice(spec.v_span_lo, spec.v_span_hi)
    u_span = slice(spec.u_span_lo, spec.u_span_hi)

    def _loop(ah):
        s_hv = (jnp.sum(hv[_tri({a: ah, u: spec.u_hi_leg, v: v_span})])
                - jnp.sum(hv[_tri({a: ah, u: spec.u_lo_leg, v: v_span})]))
        s_hu = (jnp.sum(hu[_tri({a: ah, v: spec.v_hi_leg, u: u_span})])
                - jnp.sum(hu[_tri({a: ah, v: spec.v_lo_leg, u: u_span})]))
        return spec.current_sign * (s_hv - s_hu) * dx

    return v_plane, _loop(spec.plane_index - 1), _loop(spec.plane_index)



def _spectrum(value, xp):
    """Double precision on the host; a traced record keeps its own."""
    return np.asarray(value, dtype=np.complex128) if xp is np else xp.asarray(value)


def refplane_centered_current(i_minus, i_plus, freqs, dt, xp=np):
    """Centre the two already physically stamped H spectra in space."""
    return 0.5 * (_spectrum(i_minus, xp) + _spectrum(i_plus, xp))


def refplane_zc_two_plane(v1, i1, v2, i2, xp=np):
    """Measured line impedance from the exact two-plane invariant.

    ``V^2 - Zc^2 I^2 = 4 f b`` is x-invariant on a uniform line for ANY
    load, so ``Zc^2 = (V1^2 - V2^2)/(I1^2 - I2^2)`` — parameter-free, no
    fit.  Root sign fixed to Re(Zc) >= 0.
    """
    v1, v2, i1, i2 = (_spectrum(value, xp) for value in (v1, v2, i1, i2))
    den = i1 ** 2 - i2 ** 2
    den = xp.where(den != 0, den, xp.ones_like(den))
    zc = xp.sqrt((v1 ** 2 - v2 ** 2) / den)
    return xp.where(zc.real < 0.0, -zc, zc)


def refplane_split(v, i_corr, zc, outboard_sign, xp=np):
    """(outgoing, incoming) wave pair at a plane.

    With V = trace-vs-return potential and I positive along the +line
    axis, ``(V + Zc I)/2`` travels +axis and ``(V - Zc I)/2`` travels
    -axis.  ``outgoing`` travels outboard (away from the port, into the
    DUT); ``incoming`` travels toward the port.
    """
    v = _spectrum(v, xp)
    w_plus = 0.5 * (v + zc * i_corr)
    w_minus = 0.5 * (v - zc * i_corr)
    if outboard_sign > 0:
        return w_plus, w_minus
    return w_minus, w_plus


def refplane_beta(out_near, out_far, separation_m, xp=np):
    """Measured per-bin propagation constant from the outgoing wave.

    ``out_far = out_near * exp(-j*beta*d)`` for the outboard-travelling
    wave between the plane pair (d = N*dx), so
    ``beta = -angle(out_far/out_near)/d`` — real, per frequency bin.
    """
    near, far = _spectrum(out_near, xp), _spectrum(out_far, xp)
    safe = xp.where(near != 0, near, xp.ones_like(near))
    return -xp.angle(far / safe) / float(separation_m)


def _judge_plane_line(port, separation, zc, beta):
    zc, beta = np.asarray(zc), np.asarray(beta)
    real = np.abs(zc.real)
    ratio = float(np.max(np.abs(zc.imag) / np.where(real > 0.0, real, 1.0)))
    if ratio > _ZC_IM_RE_WARN_RATIO:
        warnings.warn(
            f"reference-plane port {port}: measured line impedance has "
            f"max|Im(Zc)/Re(Zc)| = {ratio:.3f} > "
            f"{_ZC_IM_RE_WARN_RATIO} — a lossless uniform line reads "
            "a (near-)real Zc, so this indicates the reference "
            "planes sit in the port NEAR FIELD (reactive port "
            "fields contaminate the two-plane V/I invariant; "
            "measured 8.2% at N=3 vs <= 1.2% at N=10 on the "
            "canonical thru). The plane off-diagonals may be "
            "biased; increase reference_plane_cells so both planes "
            "(N and 2N cells) sit >= 10 cells from every port.",
            AccuracyWarning, stacklevel=user_stacklevel())
    turn = np.abs(beta) * separation
    if np.any(beta <= 0.0) or np.any(turn > _BETA_WRAP_GUARD_FRACTION * np.pi):
        raise ValueError(
            f"reference-plane port {port}: the measured per-bin beta "
            "is non-positive or too close to the +-pi phase-wrap "
            "limit of the two-plane measurement "
            f"(min beta = {float(np.min(beta)):.4g} rad/m, "
            f"max |beta|*N*dx = {float(np.max(turn)):.4g} rad vs "
            f"guard {_BETA_WRAP_GUARD_FRACTION}*pi = "
            f"{_BETA_WRAP_GUARD_FRACTION * np.pi:.4g} rad over the "
            f"plane separation N*dx = {separation:.4g} m). Reduce "
            "reference_plane_cells (N) or the top extraction "
            "frequency — both are known at extraction time.")


def _planes_apart(near, far, beta, separation, xp=np):
    """Distance between the wave pair at the far plane and the near one carried there, over the size of the near one."""
    (out, back), (far_out, far_back) = near, far
    miss = (abs(far_out - out * exp_j(beta, separation, unit=-1j, xp=xp)) ** 2
            + abs(far_back - back * exp_j(beta, separation, xp=xp)) ** 2)
    size = abs(out) ** 2 + abs(back) ** 2
    return xp.sqrt(miss / xp.where(size > 0, size, xp.ones_like(size)))


def _judge_planes_apart(port, freqs, apart):
    freqs, apart = np.asarray(freqs), np.asarray(apart)
    over = apart > _PLANES_APART
    if not over.any():
        return
    at = freqs[np.nonzero(over)[-1]] / 1e9
    warnings.warn(
        f"reference-plane port {port}: from {at.min():.4g} to {at.max():.4g} GHz the waves at its two planes do not "
        f"belong to one uniform line: carried from the near plane to the far one with the solved propagation constant "
        f"they miss by up to {100 * apart.max():.2g} % of their size (allowed {100 * _PLANES_APART:.2g} %), and S is "
        "off by as much or by several times that. Mostly the near field of the port, or of a part beside the line, "
        "reaches the planes. Increase reference_plane_cells or move the part.", AccuracyWarning, stacklevel=user_stacklevel())


def _plane_block(plane_v, plane_im, plane_ip, opted, offsets, signs, freqs, dt, dx, *, diagnostics=None, xp=np,
                 lines=None):
    """S of the opted ports from their plane waves, ``B A^-1`` per bin, and A.

    ``run()`` calls it on host arrays, ``forward()`` on its own records with ``xp=jax.numpy`` when they are traced.
    ``lines`` holds the impedance and wavenumber solved on a port's section; a port without one is measured from its
    two planes. A bin in which a drive has sent no wave to any plane is NaN: the record ended before.
    """
    from rfx._traced_check import traced_check
    zc, beta = {}, {}
    lengths = {p: int(offsets[p]) * float(dx) for p in opted}

    def pair(j, p, slot):
        return (_spectrum(plane_v[j, p, slot], xp),
                refplane_centered_current(plane_im[j, p, slot], plane_ip[j, p, slot], freqs, dt, xp))
    for p in opted:
        (v1, i1), (v2, i2) = pair(p, p, 0), pair(p, p, 1)

        def measured(v1, i1, v2, i2, p=p):
            z = refplane_zc_two_plane(v1, i1, v2, i2, xp)
            q = refplane_beta(refplane_split(v1, i1, z, signs[p], xp)[0],
                              refplane_split(v2, i2, z, signs[p], xp)[0], lengths[p], xp)
            traced_check("wire reference planes", "measured line", _judge_plane_line, p, lengths[p], z, q)
            return z, q
        if lines and p in lines:
            from rfx.measurement.wire_line import line_or_planes
            zc[p], beta[p] = line_or_planes(lines[p], (v1, i1, v2, i2), signs[p], measured, xp)
        else:
            zc[p], beta[p] = measured(v1, i1, v2, i2)
        near = refplane_split(v1, i1, zc[p], signs[p], xp)
        far = refplane_split(v2, i2, zc[p], signs[p], xp)
        if lines and p in lines:
            apart = _planes_apart(near, far, beta[p], lengths[p], xp)
            traced_check("wire reference planes", "waves at the two planes", _judge_planes_apart, p, freqs, apart)
            if diagnostics is not None:
                diagnostics["planes_apart"][p] = apart
        if diagnostics is not None:
            diagnostics["zc"][p], diagnostics["beta"][p] = zc[p], beta[p]
            diagnostics["plane_waves"][(p, p, 0)], diagnostics["plane_waves"][(p, p, 1)] = near, far
    outgoing, incoming = [], []
    for j in opted:
        for i in opted:
            v, current = pair(j, i, 0)
            out, back = refplane_split(v, current, zc[i], signs[i], xp)
            if diagnostics is not None:
                diagnostics["plane_waves"][(j, i, 0)] = (out, back)
                with np.errstate(divide="ignore", invalid="ignore"):
                    diagnostics["gamma_far"][(i, j)] = np.abs(out / back * exp_j(beta[i], 2 * lengths[i]))
            outgoing.append(out * exp_j(beta[i], lengths[i], xp=xp) / xp.sqrt(zc[i].real))
            incoming.append(back * exp_j(beta[i], lengths[i], unit=-1j, xp=xp) / xp.sqrt(zc[i].real))
    n = len(opted)
    A, B = (xp.stack(rows, axis=-1).reshape(-1, n, n).swapaxes(-1, -2) for rows in (outgoing, incoming))
    A = xp.where(xp.all(A == 0, axis=-2, keepdims=True), xp.asarray(xp.nan, A.dtype), A)
    block = xp.linalg.solve(A.swapaxes(-1, -2), B.swapaxes(-1, -2))
    return block, A


def plane_s_from_records(drives, freqs, dt, dx, lines=None):
    """S of wire ports that all have reference planes, from one plane record per drive in S order.

    Each drive is read in units of its own voltage, bin by bin, which cancels in S and in the line impedance: the
    derivative of that impedance divides by the fourth power of the currents, below the float32 range in SI units.
    """
    from rfx.core.jax_utils import is_tracer
    xp = jnp if any(map(is_tracer, jax.tree_util.tree_leaves(
        ([values for records in drives for _, values in records], lines)))) else np
    n = len(drives)
    offsets, signs, table = [0] * n, [0] * n, {}
    for j, records in enumerate(drives):
        for spec, values in records:
            p, slot = int(spec.port_index), int(spec.plane_slot)
            for channel in range(3):
                table[channel, j, p, slot] = values[channel]
            signs[p] = int(spec.outboard_sign)
            if slot == 0:
                offsets[p] = int(spec.n_cells_outboard)
    voltage, before, after = ({key[1:]: value for key, value in table.items() if key[0] == channel} for channel in range(3))
    for j in range(n):
        size = xp.abs(jax.lax.stop_gradient(voltage[j, j, 0]))
        unit = 1. / xp.where(size > 0., size, 1.)
        for part in (voltage, before, after):
            part.update({key: _spectrum(value, xp) * unit for key, value in part.items() if key[0] == j})
    block, _ = _plane_block(voltage, before, after, list(range(n)), offsets, signs, freqs, dt, dx, xp=xp, lines=lines)
    dtype = jnp.result_type(drives[0][0][1][0], jnp.complex64)
    return jnp.asarray(block.transpose(2, 1, 0), dtype=dtype)


def decompose_wire_s_matrix_with_reference_planes(
    v_all,
    i_all,
    z0,
    port_cell_counts,
    *,
    plane_v,
    plane_im,
    plane_ip,
    plane_enabled,
    plane_offsets,
    outboard_signs,
    freqs,
    dt,
    dx,
    return_line_diagnostics: bool = False,
    _drive_fields=None,
    v_ref=None,
    lines=None,
):
    """Shared plane-aware wire S-matrix decomposition (driver + eager entry).

    Starts from the byte-frozen legacy decomposition
    (:func:`rfx.probes.probes.decompose_wire_s_matrix`), then replaces
    the whole opted block when at least two ports opt in, using all
    opted drive passes and the reference-plane
    waves::

        A[i, j] = outgoing(plane i0, pass j) * exp(+j*beta_i*N_i*dx) / sqrt(Re Zc_i)
        B[i, j] = incoming(plane i0, pass j) * exp(-j*beta_i*N_i*dx) / sqrt(Re Zc_i)
        S_opted = B A^-1  (solved per frequency bin)

    Zc_p and beta_p come from ``lines``, the mode solved on the port's section.
    A port or bin without one is measured from its OWN drive pass (the
    strongest local signal); that measurement fails for a total reflection
    where the middle of the planes is a whole number of quarter wavelengths away.
    Entries outside the opted block retain the legacy decomposition.

    Parameters
    ----------
    v_all, i_all : (n_ports, n_ports, n_freqs) complex
        Port-cell midpoint V/I phasors (legacy accumulators) —
        ``[drive j, receive i]``.
    plane_v, plane_im, plane_ip : (n_ports, n_ports, 2, n_freqs) complex
        Raw plane accumulators ``[drive j, port p, plane slot]``; zeros
        where a port did not opt in.
    plane_enabled : (n_ports,) bool
    plane_offsets : (n_ports,) int — N per opted port (slot 1 is at 2N).
    outboard_signs : (n_ports,) int
    dt, dx : float — timestep and cell size (uniform lane).
    return_line_diagnostics : bool
        When True also return a dict with per-port measured ``zc`` and
        ``beta`` arrays plus the raw at-plane wave pairs (R5 inspection
        surface): ``diagnostics["plane_waves"][(j, p, slot)] =
        (outgoing, incoming)`` for drive pass ``j``, port ``p``'s plane
        ``slot`` (0 = reference plane, 1 = 2N plane; drive-port slot-1
        pairs and all slot-0 pairs are recorded).  These are the
        NON-de-embedded waves at the plane — the zero-free-parameter
        conservation identity ``(|out|^2 - |inc|^2)/Re(Zc)`` equals the
        net line power there. ``gamma_far[(i, j)]`` records
        ``abs(out_i/in_i * exp(+2j*beta_i*N_i*dx))`` in drive pass j.

    ``v_ref`` holds the pre-injection drive-sample reference and ``v_all``
    holds physical post-injection samples.
    """
    from rfx.probes.probes import decompose_wire_s_matrix

    S = np.array(
        decompose_wire_s_matrix(v_all, i_all, z0, port_cell_counts,
                                v_ref=v_ref),
    )
    n_ports = S.shape[0]
    opted = [p for p in range(n_ports) if bool(plane_enabled[p])]
    diagnostics: dict = {"zc": {}, "beta": {}, "opted": tuple(opted),
                         "plane_waves": {}, "gamma_far": {}, "planes_apart": {}}
    if len(opted) >= 2:
        block, A = _plane_block(
            plane_v, plane_im, plane_ip, opted, plane_offsets, outboard_signs, freqs, dt, dx,
            diagnostics=diagnostics, lines=lines)
        S[np.ix_(opted, opted, np.arange(S.shape[2]))] = block.transpose(2, 1, 0)
        if _drive_fields is not None:
            from rfx.measurement.drive_fields import reference_plane_fields
            _drive_fields[:] = reference_plane_fields(_drive_fields, A, opted)
    if return_line_diagnostics:
        return S, diagnostics
    return S
