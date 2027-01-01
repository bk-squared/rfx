"""One reference-plane resolver for microstrip (MSL) ports.

The mode reader uses the realized distance to transport both amplitudes
with its solved propagation constant. The voltage and current reader, also
where a mixed calculation falls back to it, applies the analytic phase below
to the probe-0 S matrix at the line references.

Per MSL port ``p``:

* ``L_p = s * (X(i_p + s*offset_p) - X(i_p))`` from the REALIZED node
  coordinates (``X`` = ``_msl_coord_for_index`` on the calculator's grid,
  ``i_p`` the feed index exactly as the probe ladder resolves it, ``s`` the
  direction sign). On a graded mesh this is the sum of the realized cells,
  not ``offset * dx``.
* the shift beta per bin, always the closed form:
  ``beta_p(f) = (2 pi f / c) * sqrt(eps_eff_KJ(f))`` -- the
  Kirschning-Jansen dispersion (:func:`kirschning_jansen_eps_eff`) on top of
  rfx's Hammerstad-Jensen ``eps_eff(0)``, from the port's width, height and
  the substrate eps_r the calculator resolved. The fitted beta never enters
  S; it stays a reported diagnostic.
* ``D_p = exp(-j * beta_p * L_p)`` and ``S_feed[i, j] = D_i * S[i, j] * D_j``.

The sign follows the code's DFT convention as measured (the phase of S21
falls with line length), so moving the plane outward by ``L`` multiplies by
``exp(-j*beta*L)`` per port. beta is real, so ``|D_p| = 1``: magnitudes,
singular values (passivity) and cond(A) do not change. beta depends only on
Python floats, so no gradient flows through it.

Accuracy of the closed-form beta against the simulated line (two-line beta,
two lines differing only in length, probes at the auto offset), as
beta / beta_2L - 1 on every bin of the resolved boards measured: the
microstrip chain battery thru at 100 um, 50 um and on a z-graded substrate,
and an eps_r 10.2 / h 0.6 mm board, all built with snap="declared", which
solves the drawn 600 um strip 670 um wide at 100 um cells and 635 um wide
at 50 um. With the closed form at the solved width it is -0.33 ... +0.54 %,
where the shift's phase error 2 L |beta - beta_2L| is at most 7.8e-3 rad;
with it at the drawn 600 um, -0.76 ... +0.04 % and at most 5.5e-3 rad.
On a 4-cell substrate (0.8 mm of eps_r 2.2, dx 0.2 mm, 2-18 GHz, L = 4 mm,
snap="declared", which solves its drawn 1.2 mm strip 1.34 mm wide) it is
within 1.23 % at the drawn width, where the phase error is at most
1.9e-2 rad (at most 1.33e-2 rad up to 15 GHz); at the solved width it was
not recomputed.

Scope. The shift is a pure phase factor, which is exact for a line whose
characteristic impedance equals the power-wave reference R of the port (the
closed-form Hammerstad-Jensen Z0); where the simulated line's Zc differs from
R, moving the plane along it also mixes the a and b waves, which a phase
factor does not represent. On the ``eps_override`` channel the calculator
therefore forms beta AND the reference from the permittivity the solve used
under the port line (:func:`msl_line_beta_z0`, traced), applies the phase in
that line's own reference, and only then refers S to ``impedance=``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.scale import times_measured


@dataclass(kw_only=True)
class MSLFeedPlaneFields:
    """Where a microstrip port's S is referred.

    Attributes
    ----------
    reference_plane_offsets_m : (n_ports,) float, optional
        Realized distance in metres from each port's declared feed node to
        its probe-0 node, read from the grid's node coordinates (on a graded
        mesh the sum of the realized cells). 0 for lumped/wire ports of the
        mixed calculator.
    shift_beta : (n_ports, n_freqs) float, optional
        rad/m. The closed-form beta, ``(2 pi f / c) sqrt(eps_eff(f))``:
        Hammerstad-Jensen ``eps_eff(0)`` with Kirschning-Jansen dispersion,
        from the port's width, height and resolved substrate eps_r. Never
        the fitted ``beta``. 0 for lumped/wire ports.

    For mode overlap, ``shift_beta`` is diagnostic. Transport uses ``line_gammas``.
    For V/I the line-referenced S is the probe-0 S times ``D_i D_j`` with
    ``D_p = exp(-1j * shift_beta[p] * reference_plane_offsets_m[p])``, so
    the probe-0 matrix is ``S / (D_i D_j)``. Phase only: ``|D_p| = 1``. In
    the mixed result ``S_wave`` gets the same shift.
    """
    reference_plane_offsets_m: np.ndarray | None = None
    shift_beta: np.ndarray | None = None


def kirschning_jansen_eps_eff(eps_eff0: float, width: float, height: float,
                              eps_r: float, freqs) -> np.ndarray:
    """Dispersive microstrip effective permittivity eps_eff(f).

    M. Kirschning and R. H. Jansen, "Accurate model for effective dielectric
    constant of microstrip with validity up to millimetre-wave frequencies",
    Electron. Lett. 18(6):272-274, 1982; as given in B. C. Wadell,
    Transmission Line Design Handbook, Artech House 1991, section 3.5.1:

        fn = f[GHz] * h[mm],  u = w / h
        P1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 fn)^20) u
             - 0.065683 exp(-8.7513 u)
        P2 = 0.33622 (1 - exp(-0.03442 eps_r))
        P3 = 0.0363 exp(-4.6 u) (1 - exp(-(fn / 38.7)^4.97))
        P4 = 1 + 2.751 (1 - exp(-(eps_r / 15.916)^8))
        P  = P1 P2 ((0.1844 + P3 P4) fn)^1.5763
        eps_eff(f) = eps_r - (eps_r - eps_eff0) / (1 + P)

    ``eps_eff0`` is the quasi-static value (rfx uses its Hammerstad-Jensen
    form, :func:`rfx.sources.msl_eigenmode.hammerstad_jensen_z0_eps_eff`).
    Lengths in metres, ``freqs`` in Hz.
    """
    f = np.asarray(freqs, dtype=np.float64)
    fn = (f * 1e-9) * (float(height) * 1e3)
    u = float(width) / float(height)
    er = float(eps_r)
    p1 = (0.27488 + (0.6315 + 0.525 / (1.0 + 0.0157 * fn) ** 20) * u
          - 0.065683 * np.exp(-8.7513 * u))
    p2 = 0.33622 * (1.0 - np.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1.0 - np.exp(-(fn / 38.7) ** 4.97))
    p4 = 1.0 + 2.751 * (1.0 - np.exp(-(er / 15.916) ** 8))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return er - (er - float(eps_eff0)) / (1.0 + p)


def _line_z0_eps_eff(width, height, eps_r):
    er = jnp.asarray(eps_r)
    u = float(width) / float(height)
    eps_eff0 = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 12.0 / u) ** -0.5
    if u <= 1.0:
        z0 = (60.0 / jnp.sqrt(eps_eff0)) * np.log(8.0 / u + u / 4.0)
    else:
        z0 = 120.0 * np.pi / (
            jnp.sqrt(eps_eff0) * (u + 1.393 + 0.667 * np.log(u + 1.444)))
    return z0, eps_eff0


def msl_line_beta_z0(width: float, height: float, eps_r, freqs):
    """Closed-form ``(beta(f), Z0)`` of a microstrip line, traceable in ``eps_r``.

    The same formulas as :func:`msl_closed_form_beta` and
    :func:`rfx.sources.msl_eigenmode.hammerstad_jensen_z0_eps_eff`, written
    in ``jnp`` so that ``eps_r`` may be a tracer (the permittivity an
    ``eps_override`` sets under the port line). The width/height branch is on
    Python floats. Returns ``beta`` (n_freqs,) rad/m and the scalar ``Z0``.
    """
    from rfx.grid import C0 as c0
    er = jnp.asarray(eps_r)
    u = float(width) / float(height)
    z0, eps_eff0 = _line_z0_eps_eff(width, height, er)
    f = np.asarray(freqs, dtype=np.float64)
    fn = (f * 1e-9) * (float(height) * 1e3)
    p1 = (0.27488 + (0.6315 + 0.525 / (1.0 + 0.0157 * fn) ** 20) * u
          - 0.065683 * np.exp(-8.7513 * u))
    p2 = 0.33622 * (1.0 - jnp.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1.0 - np.exp(-(fn / 38.7) ** 4.97))
    p4 = 1.0 + 2.751 * (1.0 - jnp.exp(-(er / 15.916) ** 8))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    eps_f = er - (er - eps_eff0) / (1.0 + p)
    return 2.0 * np.pi * f * jnp.sqrt(eps_f) / c0, z0


def readable_values(x):
    """The values of ``x`` as a NumPy array, or ``None`` when none exist.

    A concrete array is returned as is. Under an eager transform the values
    still exist inside the tracer: the primal of a ``grad``/``jacfwd`` tracer,
    the stacked batch of a ``vmap`` tracer (its batch axes then come first, in
    whatever order, so read only quantities whose every axis is a batch axis
    that way). Under ``jax.jit`` there are none.
    """
    from rfx.core.jax_utils import is_tracer
    if not is_tracer(x):
        return np.asarray(x)
    to_concrete = getattr(x, "to_concrete_value", None)
    value = to_concrete() if to_concrete is not None else None
    if value is not None:
        return np.asarray(value)
    for inner in ("primal", "val"):
        value = getattr(x, inner, None)
        if isinstance(value, (jax.Array, np.ndarray)):
            return readable_values(value)
    return None


def warn_msl_line_materials(calculator, entries, spans, materials, debye_spec,
                            lorentz_spec, trace_planes, *, eps_override=None):
    """Inspect the realized substrate and the cells touching the upper trace face."""
    import warnings

    from rfx._warning_origin import user_stacklevel
    from rfx.errors import AccuracyWarning
    from rfx.materials.relative_strength import RelativeStrength
    from rfx.model.volume_medium import magnetic_volumes
    from rfx.sources.msl_port import msl_axis_roles

    eps = materials.eps_r if eps_override is None else jnp.asarray(eps_override)
    for port, span, (_, top) in zip(entries, spans, trace_planes, strict=True):
        prop, width, normal, sign = msl_axis_roles(port.direction)
        feed = int(span["i_feed"])
        end = feed + int(sign) * int(port.n_probe_offset)
        section = {
            prop: slice(min(feed, end), max(feed, end) + 1),
            width: slice(span["j_lo"], span["j_hi"] + 1),
            normal: slice(span["k_lo"], span["k_hi"]),
        }
        cells = tuple(section[axis] for axis in "xyz")
        cover = dict(section)
        cover[normal] = slice(top, top + 1)
        cover[prop] = slice(min(feed, end), max(feed, end))
        cover[width] = slice(span["j_lo"], max(span["j_lo"] + 1, span["j_hi"]))
        above = eps[tuple(cover[axis] for axis in "xyz")]
        covered = readable_values(jnp.any(above != 1))
        if covered is None or np.any(covered):
            reason = ("cannot check for a dielectric cover while tracing" if covered is None
                      else "has a dielectric cover (eps_r != 1) directly above the trace")
            warnings.warn(
                f"{calculator}: MSL port {port.name!r} {reason} between the feed "
                "and the first probe. Where the result says "
                "wave_reader='voltage_current', the reference impedance and phase "
                "shift assume air above the trace, and both magnitude and phase of "
                "S can be biased. A scalar eps_r_sub does not model a cover. "
                "wave_reader='mode_overlap' solves the line with its cover.",
                AccuracyWarning, stacklevel=user_stacklevel(),
            )
        magnetic = [jnp.any(mu[cells] != 1) for mu in magnetic_volumes(materials)]
        checks = {"mu_r != 1": jnp.any(jnp.stack(magnetic))}
        for label, spec in (("Debye", debye_spec), ("Lorentz/Drude", lorentz_spec)):
            if spec is None:
                continue
            active = jnp.asarray(False)
            for pole, mask in zip(*spec):
                strength = pole.delta_eps if label == "Debye" else pole.kappa
                if isinstance(strength, RelativeStrength):
                    strength = strength.value
                if jnp.ndim(strength):
                    strength = strength[cells]
                occupied = True if mask is None else mask[cells]
                active = active | jnp.any(occupied & (strength != 0))
            checks[label] = active
        flags = readable_values(jnp.stack(tuple(checks.values())))
        if flags is None:
            reason = "cannot check permeability and dispersion while tracing"
        else:
            found = [k for k, v in zip(checks, flags.reshape(-1, len(checks)).any(axis=0)) if v]
            if not found:
                continue
            reason = "found " + ", ".join(found)
        warnings.warn(
            f"{calculator}: MSL port {port.name!r} {reason} in the substrate "
            "from the feed through the first probe. Where the result says "
            "wave_reader='voltage_current', the closed-form line impedance and phase "
            "shift assume mu_r=1 and omit material poles, which can bias both "
            "magnitude and phase of S. A scalar eps_r_sub cannot represent "
            "magnetic or frequency-dependent material response. Use a uniform, "
            "nonmagnetic, nondispersive line up to the probes.",
            AccuracyWarning, stacklevel=user_stacklevel(),
        )


def msl_line_permittivity(eps_override, *, port_name: str, direction: str,
                          i_feed: int, sign: int, n_probe_offset: int,
                          j_centre: int, k_lo: int, k_hi: int, drawn: bool = False):
    """The permittivity the solve used under a port line, for the plane shift.

    ``j_centre`` indexes the interior substrate cell beside the centre node.
    Reads ``eps_override`` on that column, every substrate cell
    ``k_lo <= k < k_hi``, over the ``n_probe_offset`` cells between the feed
    plane ``i_feed`` and probe 0.
    The shift applies ONE closed-form line over that length, so a
    permittivity that varies there is refused by name rather than read at
    one cell (per batch member under ``vmap``). Returns the value at
    that first cell, ``j_centre`` and ``(k_lo + k_hi) // 2`` -- the cell the
    calculator samples without an override -- traced. ``drawn`` says the array is the
    assembled permittivity of a traced material, not an override.
    """
    call = ("compute_msl_s_matrix with a traced material" if drawn
            else "compute_msl_s_matrix(eps_override=...)")
    row = (("Simulation.add_material", "eps_r") if drawn
           else ("Simulation.compute_msl_s_matrix", "eps_override"))
    from rfx._traced_inputs import NotJudgedTraced, host_read
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.sources.msl_port import msl_cell
    i_feed = int(i_feed) - int(sign < 0)
    i_end = i_feed + int(sign) * max(int(n_probe_offset) - 1, 0)
    i_range = range(min(i_feed, i_end), max(i_feed, i_end) + 1)
    k_range = range(int(k_lo), max(int(k_hi), int(k_lo) + 1))
    cells = [msl_cell(direction, i, j_centre, k) for i in i_range for k in k_range]
    idx = tuple(np.asarray(c) for c in zip(*cells))
    eps = jnp.asarray(eps_override)
    line = eps[idx]

    def check(lo, hi):
        lo, hi = np.asarray(lo), np.asarray(hi)
        if np.any(hi - lo > 1e-6 * np.maximum(np.abs(hi), 1.0)):
            raise NotImplementedError(
                f"{call}: MSL port {port_name!r} "
                f"sees a permittivity from {float(np.min(lo)):.6g} to "
                f"{float(np.max(hi)):.6g} under its line between the feed plane "
                f"and probe 0 ({len(i_range)} cells along the line, substrate "
                "cells under the trace centre). The plane shift moves S along "
                "that length with one closed-form line, which a varying "
                "permittivity does not have. Keep it uniform under each "
                "port line from the feed to probe 0, or move the probes with "
                "n_probe_offset.")

    extrema = (jnp.min(line), jnp.max(line))
    try:
        lo, hi = host_read([row], extrema)
    except NotJudgedTraced:
        lo, hi = (readable_values(value) for value in extrema)
        if lo is None or hi is None:
            raise TracedStructureRefusal(
                f"{call}: MSL port {port_name!r} "
                "refers S from probe 0 to its feed plane with one line formed from "
                "the permittivity under the line, and must check that it is "
                "uniform there; under jax.jit it has no value to check. "
                "Call it outside jax.jit (jax.grad and jax.jacfwd work).")
        check(lo, hi)
    else:
        check(lo, hi)
    return eps[msl_cell(direction, i_feed, j_centre, (int(k_lo) + int(k_hi)) // 2)]


def msl_closed_form_beta(width: float, height: float, eps_r: float,
                         freqs) -> np.ndarray:
    """``beta(f) = (2 pi f / c) sqrt(eps_eff_KJ(f))`` in rad/m (float64)."""
    from rfx.grid import C0 as c0
    from rfx.sources.msl_eigenmode import hammerstad_jensen_z0_eps_eff
    _, eps_eff0 = hammerstad_jensen_z0_eps_eff(width, height, eps_r)
    f = np.asarray(freqs, dtype=np.float64)
    eps_f = kirschning_jansen_eps_eff(eps_eff0, width, height, eps_r, f)
    return 2.0 * np.pi * f * np.sqrt(eps_f) / c0


@dataclass(frozen=True)
class MSLPlaneShift:
    """Resolved feed-plane shift for the MSL ports of one calculator call."""
    offsets_m: np.ndarray
    shift_beta: np.ndarray


def msl_feed_to_probe0_distance(grid, port, n_probe_offset: int,
                                probe0_coordinate: float) -> float:
    """Realized distance (m) from a port's feed node to its probe-0 node.

    ``port`` is the calculator's :class:`~rfx.sources.msl_port.MSLPort`;
    ``probe0_coordinate`` is the calculator's own ``probe_xs[p][0]``, which
    this asserts equals the node the formula lands on (one ladder, two
    readers).
    """
    from rfx.sources.msl_port import (
        _MSL_AXIS_INDEX,
        _msl_coord_for_index,
        _msl_position_to_index,
        msl_axis_roles,
        msl_physical_point,
        msl_solved_width,
    )
    prop, _w, _n, sign_f = msl_axis_roles(port.direction)
    sign = int(sign_f)
    idx = _msl_position_to_index(
        grid, msl_physical_point(port.direction, port.feed_x,
                                 msl_solved_width(grid, port)[0], port.z_lo))
    i_feed = int(idx[_MSL_AXIS_INDEX[prop]])
    x_feed = float(_msl_coord_for_index(grid, prop, i_feed))
    x_probe0 = float(_msl_coord_for_index(
        grid, prop, i_feed + sign * int(n_probe_offset)))
    if x_probe0 != float(probe0_coordinate):
        raise AssertionError(
            "MSL feed-plane resolver: probe 0 of the resolver "
            f"({x_probe0!r} m) is not the calculator's probe 0 "
            f"({float(probe0_coordinate)!r} m); the plane shift would be "
            "taken over a different distance than the one S was measured "
            "across.")
    distance = sign * (x_probe0 - x_feed)
    if not distance > 0.0:
        raise AssertionError(
            f"MSL feed-plane resolver: realized feed-to-probe-0 distance "
            f"{distance!r} m is not positive (feed node {x_feed!r} m, "
            f"probe 0 {x_probe0!r} m, direction {port.direction!r}).")
    return float(distance)


def resolve_msl_planes(grid, ports, n_probe_offsets, probe0_coordinates,
                       widths, heights, eps_r, freqs) -> MSLPlaneShift:
    """Resolve L and the closed-form shift beta per MSL port.

    Parameters
    ----------
    grid : the calculator's realized grid.
    ports : sequence of :class:`~rfx.sources.msl_port.MSLPort`.
    n_probe_offsets : resolved ``n_probe_offset`` per port (cells).
    probe0_coordinates : the calculator's ``probe_xs[p][0]`` per port.
    widths, heights : the port's declared trace width and substrate height.
    eps_r : the substrate eps_r the calculator resolved per port
        (``eps_r_sub`` or the rasterized cell under the trace).
    freqs : (n_freqs,) Hz.
    """
    offsets = np.asarray([
        msl_feed_to_probe0_distance(grid, port, off, x0)
        for port, off, x0 in zip(ports, n_probe_offsets, probe0_coordinates)
    ], dtype=np.float64)
    from rfx.core.jax_utils import is_tracer
    if any(map(is_tracer, eps_r)):
        beta = jnp.stack([msl_line_beta_z0(w, h, er, freqs)[0]
                          for w, h, er in zip(widths, heights, eps_r)])
    else:
        beta = np.stack([msl_closed_form_beta(w, h, er, freqs)
                         for w, h, er in zip(widths, heights, eps_r)])
    return MSLPlaneShift(offsets_m=offsets, shift_beta=beta)


def feed_plane_factors(offsets_m, shift_beta):
    """``D_p(f) = exp(-j beta_p(f) L_p)`` as a complex128 (n_ports, n_freqs) array.

    The one place the feed-plane phase factor is formed: the calculators (through
    :func:`apply_feed_plane_shift`) and the dump replay both read it.
    """
    phase = (np.asarray(shift_beta, dtype=np.float64)
             * np.asarray(offsets_m, dtype=np.float64)[:, None])
    return np.exp(-1j * phase)


def apply_feed_plane_shift(S, offsets_m, shift_beta):
    """``S_feed[i, j, f] = D_i(f) * S[i, j, f] * D_j(f)``, ``D = exp(-j beta L)``.

    ``offsets_m`` (n_ports,) and ``shift_beta`` (n_ports, n_freqs) cover
    every port of ``S``; a port with ``L = 0`` (a lumped/wire port in the
    mixed calculator) has ``D = 1`` exactly. D is formed in float64 and cast
    to S's dtype.
    """
    S = jnp.asarray(S)
    if isinstance(shift_beta, jax.Array):
        phase = jnp.asarray(shift_beta) * jnp.asarray(offsets_m)[:, None]
        d = jnp.exp(-1j * phase).astype(S.dtype)
    else:
        d = jnp.asarray(feed_plane_factors(offsets_m, shift_beta)).astype(S.dtype)
    return times_measured(times_measured(S, d[:, None, :]), d[None, :, :])


def full_port_shift(n_ports, msl_port_indices, plane: MSLPlaneShift):
    """Embed the MSL rows of ``plane`` into all-port arrays (others L = 0)."""
    idx = list(msl_port_indices)
    offsets = np.zeros(n_ports, dtype=np.float64)
    offsets[idx] = plane.offsets_m
    beta = np.zeros((n_ports, plane.shift_beta.shape[1]), dtype=np.float64)
    beta[idx] = plane.shift_beta
    return offsets, beta
