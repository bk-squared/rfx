"""Reflection of the shipped absorber at normal incidence, from its profile."""
import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.yee import EPS_0, MU_0


def normal_reflection(freq, cell, dt, layers, *, kappa_max=1.0, alpha_max):
    """Field returned over field incident for a wave in vacuum normal to one absorbing face.

    Solves the shipped staggered profile and the metal wall behind it at one frequency.
    """
    from rfx.boundaries.cpml import _cpml_profile
    courant = float(dt) / (float(cell) * np.sqrt(EPS_0 * MU_0))
    half = np.pi * freq * float(dt)
    phase = np.arcsin(np.sin(half) / courant)

    def rows(offset):
        with jax.ensure_compile_time_eval():
            p = _cpml_profile(layers, float(dt), float(cell), kappa_max=kappa_max, sample_offset=offset,
                              alpha_max=alpha_max, dtype=jnp.float32)
            b, c, kappa = (np.asarray(v, dtype=np.float64) for v in (p.b, p.c, p.kappa))
        return 2j * np.sin(half) / (courant * (1 / kappa + c / (1 - b * np.exp(-2j * half))))

    electric, magnetic = rows(0.0), rows(0.5)
    admittance = 1 / magnetic[0]
    for i in range(1, layers):
        admittance = 1 / (magnetic[i] + 1 / (admittance + electric[i]))
    return float(abs((np.exp(-1j * phase) - admittance) / (np.exp(1j * phase) + admittance)))
