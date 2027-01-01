"""Passive diagonal edge laws for concrete scalar dispersive materials."""

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_inputs import _has_tracer
from rfx.core.yee import EPS_0
from rfx.errors import RfxUnsupported
from rfx.geometry._lossy_edges import loss_factor_per_sigma
from rfx.geometry.csg import _material_masks
from rfx.geometry.magnetic_smoothing import ROUNDING
from rfx.materials.pole_map import is_map
from rfx.materials.relative_strength import RelativeStrength
from rfx.model.edge_relaxation import shifted_poles
from rfx.model.loss_fade import LAW_ALONE, _over_edges
from rfx.model.pole_support import coefficient_box, mask_support, on_box
from rfx.model.thin_wire import scale_electric
from rfx.model.volume_medium import pole_support


def _refuse(reason):
    raise RfxUnsupported(f"subpixel_smoothing=True {reason}. Use subpixel_smoothing=False.")


def _dispersive(mat):
    return mat.debye_poles or mat.lorentz_poles


def concrete_media(sim):
    """Check declarations before sampling, independently of the trace of the assembled grid arrays."""
    mats = {e.material_name: sim._resolve_material(e.material_name) for e in sim._geometry}
    names = [name for name, mat in mats.items() if _dispersive(mat)]
    if not names:
        return None
    for e in sim._geometry:
        name, mat = e.material_name, mats[e.material_name]
        if _has_tracer(mat, 6) or _has_tracer(e.shape):
            _refuse(f"cannot average traced material values or coordinates of {name!r}")
        if any(map(is_map, mat.lorentz_poles or ())):
            _refuse(f"cannot smooth LorentzPoleMap in {name!r}")
    for field in ("dx", "domain", "dx_profile", "dy_profile", "dz_profile", "dt_pin"):
        if _has_tracer(getattr(sim, "_" + field, None)):
            _refuse(f"cannot use traced {field} for {names[0]!r}")
    return mats


def _fit(e, base, slope, far, near):
    """Separate parallel and series slopes using increments of 8e and 2e. For a plane c = 1/e - F'/F.

    A share of other media below ``ROUNDING`` of the edge is none: the face lies on the plane.
    """
    first = slope * e * 8
    bend = first - (far - base)
    tol = 12 * np.finfo(float).eps * far
    normal = np.maximum(0., 1. - slope * e / base)
    curved = (bend > tol) & (first > 0) & (normal > 1e-10)
    series = np.abs((far - base) - first / (1 + 8 * normal)) <= tol
    ratio = (.25 * first - (near - base)) / np.where(curved, bend, 1.)
    pole = np.clip((ratio - .0625) / np.maximum(.25 * (.25 - ratio), 1e-12), 0., 8.)
    r = np.clip(bend * (1 + pole) / (8 * e * np.where(pole > 0, pole, 1.)), 0., slope)
    r = np.where(curved, np.where(series, slope, r), 0.)
    r = np.where(r * e > ROUNDING * base, r, 0.)
    return slope - r, r, np.where(curved, np.where(series, normal, pole / 8) / e, 0.)


def _response(mat):
    """Two materials of one response, to six digits, are one medium, whatever their names and the split of their poles."""
    poles: dict = {}
    debye = [((p.tau,), float(p.delta_eps)) for p in mat.debye_poles or ()]
    lorentz = [((p.omega_0, p.delta), _strength(p)) for p in mat.lorentz_poles or ()]
    for rates, strength in (*debye, *lorentz):
        key = tuple(f"{float(v):.6g}" for v in rates)
        poles[key] = poles.get(key, 0.) + strength
    return (*(f"{float(v):.6g}" for v in (mat.eps_r, mat.sigma)),
            frozenset((key, f"{strength:.6g}") for key, strength in poles.items() if strength))


def _live(mat):
    """The material without poles of no strength: one beside a pole of the other kind makes no mixture."""
    return replace(mat, debye_poles=[p for p in mat.debye_poles or () if float(p.delta_eps)],
                   lorentz_poles=[p for p in mat.lorentz_poles or () if _strength(p)])


def _strength(p):
    k: Any = p.kappa
    return float(k.reference) * float(k.value) if isinstance(k, RelativeStrength) else float(k)


def _peak(mat, sigma):
    """For T = max |chi/eps_inf| < 1 the series remainder is bounded by 2 T²/(1-T)²."""
    if sigma:
        return np.inf
    peak = sum(float(p.delta_eps) for p in mat.debye_poles or ())
    for p in mat.lorentz_poles or ():
        omega, delta = float(p.omega_0), float(p.delta)
        w2 = max(0., omega**2 - 2 * delta**2)
        minimum = np.hypot(omega**2 - w2, 2 * delta * np.sqrt(w2))
        if minimum == 0 and _strength(p):
            return np.inf
        peak += _strength(p) / (minimum or 1.)
    return peak / float(mat.eps_r)


def _terms(dt, name, mat, sigma, law):
    """Use the same slots for parallel and shifted poles unless both occur on one edge."""
    b, r, c, shared = law
    debye, lorentz = mat.debye_poles or (), mat.lorentz_poles or ()
    if np.any(r):
        if sigma < 0 or any(float(p.tau) <= 0 or float(p.delta_eps) < 0 for p in debye) or any(
                float(p.delta) < 0 or _strength(p) < 0 for p in lorentz):
            _refuse(f"requires passive poles and conductivity across a cut face of {name!r}")
        if lorentz and (debye or sigma):
            other = "Debye" if debye else "conductivity"
            _refuse(f"cannot mix {other} and Lorentz poles across a cut face of {name!r}")
        if len({float(p.delta) for p in lorentz}) > 1:
            _refuse(f"needs equal Lorentz damping across a cut face of {name!r}")
    b, r = np.where(shared, b + r, b), np.where(shared, 0., r)
    for family in (debye, lorentz):
        electric = family is debye
        if electric:
            rates = [dt / float(p.tau) for p in family]
            strengths = [float(p.delta_eps) * g for p, g in zip(family, rates)]
        else:
            rates = [(float(p.omega_0) * dt)**2 for p in family]
            strengths = [_strength(p) * dt**2 for p in family]
        rows = [(g, b * a) for g, a in zip(rates, strengths)]
        if rows and np.any(r):
            if electric and sigma:
                rates.append(0.)
                strengths.append(sigma * (dt / EPS_0))
            overlap = np.any((b > 0) & (r > 0))
            for i, (q, a) in enumerate(shifted_poles(rates, strengths, c)):
                if overlap or i >= len(rows):
                    rows.append((q, r * a))
                else:
                    g, u = rows[i]
                    rows[i] = np.where(r > 0, q, g), u + r * a
        result: list[tuple] = []
        for i, (q, a) in enumerate(rows):
            if electric:
                result.append((2 * q / (2 + q), EPS_0 * a / (2 + q)))
            else:
                delta = float(family[i % len(family)].delta) * dt
                result.append((2 * delta / (1 + delta), q / (1 + delta), EPS_0 * a / (1 + delta)))
        yield result


def _pack(rows, dtype):
    """Store neutral factors outside the pole's support."""
    if not rows:
        return None
    neutral = [(*(np.where(row[-1] != 0, v, 1.) for v in row[:-1]), row[-1]) for row in rows]
    return tuple(tuple(jnp.asarray(v, dtype) for v in np.stack(column, axis=1)) for column in zip(*neutral))


def reserve_oscillators(xp, eps, rows):
    """Take from each edge's permittivity what its Lorentz poles use of the time step.

    At z=-1 a passive Debye term vanishes and the oscillator denominator is 4 - 2 damping - restoring.
    """
    left = []
    for e, damping, restoring, strength in zip(eps, *rows):
        gap = 4 - 2 * damping - restoring
        charge = xp.where(gap > 0, strength / EPS_0 / xp.where(gap > 0, gap, 1.), xp.inf)
        used = xp.sum(xp.where(strength != 0, charge, 0.), axis=0)
        left.append(xp.where(xp.any(strength != 0, axis=0), xp.maximum(e * (1 - 1e-5) - used, 0.), e))
    return tuple(left)


def _cells(grid, entries, names, periodic, mats, resonant):
    """Last dielectric wins, including a later cover of the last cell of a pole material.

    ``resonant`` marks the entries declared with a Lorentz or Drude pole. The others own the absorber cells that
    the assembler gives their Debye poles.
    """
    from rfx.geometry.rasterize_grid import interior_lattice_mask

    codes = {name: i for i, name in enumerate(mats, 1) if _dispersive(mats[name])}
    owners = np.zeros(grid.shape, int)
    statics = [np.ones(grid.shape), np.zeros(grid.shape), np.ones(grid.shape), np.zeros(grid.shape)]
    kept, order = np.zeros(grid.shape, bool), np.zeros(grid.shape, np.int32)
    masks = _material_masks(grid, [e.shape for e in entries])
    for rank, (entry, held, mask) in enumerate(zip(entries, resonant, masks, strict=True), 1):
        mat, mask = mats[entry.material_name], np.asarray(mask)
        owners[mask] = codes.get(entry.material_name, 0)
        kept[mask], order[mask] = held, rank
        for cells, value in zip(statics, (mat.eps_r, mat.sigma, mat.mu_r, mat.chi3)):
            cells[mask] = float(value)
    owners = _through_absorber(grid, owners, statics, kept, order)
    physical = interior_lattice_mask(owners, grid, cell_axes=(True,) * 3)
    pads = [(getattr(grid, f"pad_{a}_lo"), getattr(grid, f"pad_{a}_hi")) for a in "xyz"]
    cells = tuple(slice(0, n - int(n > 1 and not wrap)) for n, wrap in zip(grid.shape, periodic))
    for name, code in codes.items():
        own = owners == code
        if mats[name].lorentz_poles and np.any(own[cells] & ~physical[cells]):
            _refuse(f"finds Lorentz or Drude material {name!r} in an absorbing pad. End it at the domain face")
        if name in names and not np.any(own & physical):
            _refuse(f"sees {name!r} on an edge but no cell centre inside the physical domain holds it")
    if not any(lo or hi for lo, hi in pads):
        return {}, False, False
    interior = tuple(slice(lo, n-hi) for n, (lo, hi) in zip(grid.shape, pads))
    continued = np.pad(owners[interior] > 0, pads, mode="edge")
    outside = np.ones(grid.shape, bool)
    outside[tuple(slice(lo, n - hi - 1 if hi else n) for n, (lo, hi) in zip(grid.shape, pads))] = False

    def incident(mask):
        return np.asarray(_over_edges(grid, mask.astype(np.float32), periodic)) > 0
    return {k: owners == codes[k] for k in names}, incident(outside), incident(continued | (owners > 0))


def _through_absorber(grid, owners, statics, resonant, order):
    """Continue the owners by the assembler's rule, except cells under a Lorentz or Drude declaration."""
    from rfx.geometry.rasterize_grid import extend_cpml_pad_materials

    pads = (grid.pad_x_lo, grid.pad_x_hi, grid.pad_y_lo, grid.pad_y_hi, grid.pad_z_lo, grid.pad_z_hi)
    codes = np.unique(owners[~resonant & (owners > 0)])
    if not codes.size or not any(pads):
        return owners
    with jax.ensure_compile_time_eval():
        eps_r, sigma, mu_r, chi3 = (jnp.asarray(a) for a in statics)
        carried = extend_cpml_pad_materials(
            eps_r, sigma, mu_r, *pads, dispersion_pole_mask=jnp.asarray(resonant), chi3=chi3,
            drawn_order=jnp.asarray(order),
            carried_masks=tuple(jnp.asarray((owners == code) & ~resonant) for code in codes))[4:]
    result = np.where(resonant, owners, 0)
    for code, mask in zip(codes, carried, strict=True):
        result[np.asarray(mask)] = code
    return result


def smooth_poles(sim, grid, mats, entries, build, ordinary, materials, sigma_given):
    """Only edges holding a pole medium change. Absorbing pads keep the law of their cells."""
    from rfx._internal._precision import resolve_coefficient_dtype
    dtype = resolve_coefficient_dtype(sim._precision)
    if _has_tracer(grid.dt):
        _refuse(f"cannot use traced dt for {next(k for k in mats if _dispersive(mats[k]))!r}")
    if sim._precision == "float64" or sim._waveguide_ports:
        feature = "precision='float64'" if sim._precision == "float64" else "waveguide ports"
        _refuse(f"with poles does not support {feature}")
    first: dict = {}
    resonant = [bool(mats[e.material_name].lorentz_poles) for e in entries]
    mats = {**mats, **{k: _live(mats[k]) for k in {e.material_name for e in entries}}}
    entries = [replace(e, material_name=first.setdefault(_response(mats[e.material_name]), e.material_name))
               for e in entries]
    keys = [e.material_name for e in entries]
    values = tuple(float(mats[k].eps_r) for k in keys)
    sigmas = {k: 0. if sigma_given else float(mats[k].sigma) for k in keys}
    media = [k for k in sigmas if _dispersive(mats[k]) or sigmas[k]]
    directions = [tuple(float(k == name) for k in keys) for name in media]
    samples = [(values, directions)] + [(tuple(e * (1 + rise*d) for e, d in zip(values, direction)), ())
                                        for direction in directions for rise in (8., 2.)]
    with jax.enable_x64():
        base, *higher = build(samples=samples, keys=keys)
    eps = np.asarray(base.diagonal)
    slopes = {k: np.where(np.asarray(s) * float(mats[k].eps_r) > ROUNDING * eps, s, 0.) for k, s in zip(media, base.sigma)}
    names = [k for k in media if _dispersive(mats[k]) and np.any(slopes[k])]
    periodic = sim._periodic_flags()
    owners, outside, continued = _cells(grid, entries, names, periodic, mats, resonant)
    if not names:
        return ordinary()
    visible = np.logical_or.reduce([slopes[k] > 0 for k in names])
    pad = outside & (visible | continued)
    shared = sum(s > 0 for s in slopes.values()) > 1
    peak = np.zeros_like(eps)
    laws = {}
    for i, k in enumerate(media):
        mat, sigma = mats[k], sigmas[k]
        e = float(mat.eps_r)
        held = (slopes[k] > 0) & visible
        if not held.any():
            continue
        if sigma * loss_factor_per_sigma(float(sim._freq_max) / 2) / e > LAW_ALONE:
            _refuse(f"cannot average strong conductivity of {k!r} on an edge of {', '.join(names)}")
        peak = np.maximum(peak, np.where(held, _peak(mat, sigma), 0.))
        far, near = (np.asarray(s.diagonal) for s in higher[2*i:2*i+2])
        laws[k] = _fit(e, eps, slopes[k], far, near)
    across = visible & shared & (sum(r for _, r, _ in laws.values()) > 0)
    if np.any(across & (peak > 1 / (1 + np.sqrt(2 / .001)))):
        _refuse(f"cannot bound the shared normal edge error below 1e-3 for materials {', '.join(laws)}")
    bulk = np.zeros_like(eps)
    drows, lrows = [], []
    for k, (b, r, c) in laws.items():
        bulk += np.where(shared, slopes[k], b) * sigmas[k]
        if k in names:
            if pad.any():
                weight = np.asarray(_over_edges(grid, owners[k].astype(np.float32), periodic))
                b, r = np.where(pad, weight, b), np.where(pad, 0., r)
            d, l = _terms(float(grid.dt), k, mats[k], sigmas[k], (b, r, c, shared))
            drows.extend(d)
            lrows.extend(l)
    edges = ordinary()

    def combine(new, old, cells):
        result = tuple(jnp.where(mask, jnp.asarray(a, dtype), b) for mask, a, b in zip(visible, new, old))
        if pad.any():
            return tuple(jnp.where(mask, m, a) for mask, m, a in zip(pad, _over_edges(grid, cells, periodic), result))
        return result

    diagonal = combine(eps, edges.diagonal, getattr(materials, "eps_r", None))
    loss = None if sigma_given else combine(bulk, edges.sigma or (sigmas[keys[0]],)*3,
                                            getattr(materials, "sigma", None))
    poles = _pack(drows, dtype), _pack(lrows, dtype)
    return replace(edges, diagonal=diagonal, sigma=loss, poles=poles)


def edge_specs(smoothing, edges, debye, lorentz):
    """Do not start an ADE update for a family entirely hidden by later paints."""
    if smoothing is not True:
        return debye, lorentz
    d, l = getattr(edges, "poles", None) or (None, None)
    return debye if d else None, lorentz if l else None


def attach_poles(materials, edges):
    """Install the finished diagonal directly on the ADE operands, including stamps."""
    def realize(original, coefficients):
        if (original is None) != (coefficients is None):
            _refuse("requires matching cell and edge pole families")
        if original is None:
            return None
        strength = scale_electric(coefficients[-1], materials.wire_factors)
        shape = materials.eps_r.shape
        weights = pole_support(strength)
        box = mask_support(shape, None, high_wall=(False,) * 3, weights=weights)
        terms = (*coefficients[:-1], strength)
        if (stored := coefficient_box(box)) is not None:
            with jax.ensure_compile_time_eval():
                terms = jax.tree.map(lambda a: on_box(a, stored), terms)
        return original._replace(coefficients=terms, box=box)

    comp = materials.components
    if getattr(materials.mu_r_wire, "edges", ()):
        raise RfxUnsupported("Smoothed poles cannot share a wire-port radius stamp. "
                             "Use radius=None or subpixel_smoothing=False.")
    comp = replace(comp, eps=edges.volume_eps or edges.diagonal, eps_update=edges.diagonal,
                   tensor=None, smoothed_poles=True,
                   debye=realize(comp.debye, edges.poles[0]), lorentz=realize(comp.lorentz, edges.poles[1]))
    return materials._replace(components=comp)
