"""Stored energy of the discrete material and circuit updates, in 2 J / eps0."""

import jax.numpy as jnp

from rfx.core.yee import EPS_0


def wide(x):
    """Promote mixed storage before forming products."""
    x = jnp.asarray(x)
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def dot(a, b):
    return a * b if not jnp.iscomplexobj(a) else jnp.real(jnp.conj(a) * b)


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


def pole_energy(carry, debye, lorentz, region, volume, e_axes):
    """Integrate on the same E control volumes and interior as the field term."""
    total = 0
    sl = (slice(None), *region)
    for axis in e_axes:
        name = "xyz"[axis]
        dv = wide(volume[0][axis]) if isinstance(volume, tuple) else volume
        if debye is not None:
            p = wide(getattr(carry["debye"], "p" + name)[sl]) / EPS_0
            alpha = wide(debye.alpha[sl])
            beta = wide(debye.beta[axis][sl]) / EPS_0
            density = _divide_active((1 - alpha) * dot(p, p), 2 * beta)
            total += jnp.sum(density * dv)
        if lorentz is not None:
            state = carry["lorentz"]
            e = wide(getattr(carry["fdtd"], "e" + name)[region])
            p = wide(getattr(state, "p" + name)[sl]) / EPS_0
            v = wide(getattr(state, "v" + name)[sl]) / EPS_0
            density = _lorentz(e, p, v,
                               wide(_component(lorentz.damping, axis)[sl]),
                               wide(_component(lorentz.restoring, axis)[sl]),
                               wide(lorentz.c[axis][sl]))
            total += jnp.sum(density * dv)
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
