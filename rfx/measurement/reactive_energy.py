"""Stored energy of the discrete material and circuit updates, in 2 J / eps0."""

import jax.numpy as jnp

from rfx.core.yee import EPS_0


def wide(x):
    """Promote mixed storage before forming products."""
    x = jnp.asarray(x)
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def dot(a, b):
    return a * b if not jnp.iscomplexobj(a) else jnp.real(jnp.conj(a) * b)


def _cells(volume, rows):
    """Cell volumes on ``rows``; an axis of one size keeps its single entry."""
    if jnp.ndim(volume) != 3:
        return volume
    return volume[tuple(row if n > 1 else slice(None) for row, n in zip(rows, volume.shape))]


def _component(values, axis):
    return values[axis] if isinstance(values, tuple) else values


def _divide_active(numerator, coupling):
    """An edge with zero oscillator strength contributes zero, without a 0/0."""
    value = numerator / jnp.where(coupling == 0, 1, coupling)
    return jnp.where(coupling > 0, value,
                     jnp.where((coupling == 0) & (numerator == 0), 0, jnp.inf))


def _lorentz(e, p, v, damping, restoring, c):
    """P and v are normalized by eps0. v = P[n] - P[n-1].

    For (1+a)w = (1-a)v - b P + k E, w = P[n+1] - P[n],
    the storage increment is (E + E_next).w - a |w+v|²/k.
    The update stores (2a, b, eps0*k)/(1+a). Keep the E.v term
    even for a Drude pole, where b vanishes.
    """
    kinetic = (1 - damping / 2) * dot(v, v)
    potential = dot(restoring * p, p - v)
    return _divide_active(kinetic + potential, c / EPS_0) + dot(e, v)


def _held(values, axis, box, fields, stored):
    """The coefficients at the poles' rows, from an array on the pole box or on the whole grid."""
    value = _component(values, axis)
    on_box = box is not None and value.shape[-3:] == box.shape
    return wide(value[(slice(None), *(stored if on_box else fields))])


def _pole_rows(box, region):
    """The rows of ``region`` that hold poles: in the field arrays, in the stored polarization and in the region."""
    if box is None:
        return region, region, (slice(None),) * 3
    rows = []
    for part, (lo, hi), n in zip(region, box.bounds, box.domain_shape, strict=True):
        first, last, _ = part.indices(n)
        low = max(first, lo)
        rows.append((low, max(low, min(last, hi)), lo, first))
    return (tuple(slice(low, high) for low, high, _, _ in rows),
            tuple(slice(low - lo, high - lo) for low, high, lo, _ in rows),
            tuple(slice(low - first, high - first) for low, high, _, first in rows))


def pole_energy(carry, debye, lorentz, region, volume, e_axes):
    """Integrate on the same E control volumes and interior as the field term."""
    total = 0
    for axis in e_axes:
        name = "xyz"[axis]
        dv = wide(volume[0][axis]) if isinstance(volume, tuple) else volume
        if debye is not None:
            state = carry["debye"]
            fields, stored, inside = _pole_rows(state.box, region)
            p = wide(getattr(state, "p" + name)[(slice(None), *stored)]) / EPS_0
            relax, beta = (_held(value, axis, state.box, fields, stored) for value in (debye.relax, debye.beta))
            beta = beta / EPS_0
            density = _divide_active(relax * dot(p, p), 2 * beta)
            total += jnp.sum(density * _cells(dv, inside))
        if lorentz is not None:
            state = carry["lorentz"]
            fields, stored, inside = _pole_rows(state.box, region)
            e = wide(getattr(carry["fdtd"], "e" + name)[fields])
            p = wide(getattr(state, "p" + name)[(slice(None), *stored)]) / EPS_0
            v = wide(getattr(state, "v" + name)[(slice(None), *stored)]) / EPS_0
            damping, restoring, c = (_held(value, axis, state.box, fields, stored) for value in (
                lorentz.damping, lorentz.restoring, lorentz.c))
            total += jnp.sum(_lorentz(e, p, v, damping, restoring, c) * _cells(dv, inside))
    return total


def circuit_energy(states, metas, region, e_axes):
    """The trapezoidal solve stores L I² and Q²/C per edge before normalization.

    A folded capacitor is already in eps_update. A series branch without
    an inductor stores a midpoint current, which contributes no magnetic energy.
    """
    total = 0
    for state, meta in zip(states, metas, strict=True):
        if "xyz".index(meta.component[1]) not in e_axes:
            continue
        if not all(s.start <= i < s.stop for s, i in zip(region, (meta.i, meta.j, meta.k), strict=True)):
            continue
        if meta.has_inductor:
            inductance = meta.dt * meta.dx / meta.dt_dx_over_L
            current = wide(state.inductor_current)
            total += (inductance / EPS_0) * dot(current, current)
        if meta.is_series and meta.has_capacitor:
            inverse_c = meta.dt_over_C_dx * meta.dx / meta.dt
            charge = wide(state.capacitor_charge)
            total += dot(charge / EPS_0, charge * inverse_c)
    return total
