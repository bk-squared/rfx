"""Least-squares measurement of forward and backward MSL waves."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from rfx._internal._precision import HIGHEST
from rfx.measurement.two_wave_fit import column_rounding, two_directions, two_wave_amplitudes


def _wave_columns(x, beta):
    x_c = x.astype(jnp.complex64)
    columns = jnp.stack([jnp.exp(-1j * beta * x_c), jnp.exp(+1j * beta * x_c)], axis=-1)
    return columns, column_rounding(jnp.abs(beta) * jnp.abs(x))


def two_waves_seen(x, beta):
    """Whether the probes tell the two directions apart: not with a whole number of half waves between them."""
    return two_directions(*_wave_columns(x, beta))


def _sum_of_squares(values):
    return jnp.sum(values.real ** 2 + values.imag ** 2)


def _lstsq_alpha_gamma(
    v: jnp.ndarray, x: jnp.ndarray, beta: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Solve ``V_n = α e^{−jβx_n} + γ e^{+jβx_n}`` for one β by SVD lstsq.

    Parameters
    ----------
    v : (N,) complex
        Voltage phasors at the N probe positions.
    x : (N,) real
        Probe positions (metres), measured along the propagation axis.
    beta : scalar complex
        Trial propagation constant (rad/m).  Complex β allows a small
        imaginary (loss) part.

    Returns
    -------
    alpha, gamma : scalar complex
        Forward / backward wave amplitudes at ``x = 0``.
    residual : scalar real
        Squared L2 norm of ``V − (α e^{−jβx} + γ e^{+jβx})``. It has a
        derivative where the fit is exact; its root has none.
    """
    a_mat, rounding = _wave_columns(x, beta)
    sol = two_wave_amplitudes(a_mat, v, rounding)
    alpha = sol[0]
    gamma = sol[1]
    pred = jnp.matmul(a_mat, sol, precision=HIGHEST)
    return alpha, gamma, _sum_of_squares(v - pred)


def _msl_fit_conditioning(x, beta, alpha, gamma):
    """Return phase span and per-probe fit conditioning, detached from AD.

    Centering changes only the wave amplitudes. Subtracting a multiple of
    sin(beta*y) from the beta column leaves its orthogonal residual unchanged:
    y*cos(beta*y) becomes y*(cos(beta*y) - sinc(beta*y/pi)). This exact
    identity removes the projection of a first-order column from the odd
    term y*cos(beta*y), but cos(beta*y) - sinc(beta*y/pi) ≈ -(beta*y)**2/3
    still subtracts two numbers near 1 in float32. The odd term dominates
    sigma_perp only near a voltage null at the centre (a + g ≈ 0); the even
    term -(a + g)*y*sin(beta*y) has no such cancellation. No small-phase
    series is used.
    The projections use the equivalent
    well-scaled wave basis {cos(beta*y), y*sinc(beta*y/pi)}, orthogonalized
    column by column: a complex QR has no kernel on the Apple GPU backend.
    """
    x, beta, alpha, gamma = jax.tree.map(
        jax.lax.stop_gradient, (x, beta, alpha, gamma))
    centre = jnp.mean(x)
    y = x - centre

    def per_bin(b, a, g):
        a = a * jnp.exp(-1j * b * centre)
        g = g * jnp.exp(1j * b * centre)
        phase = b * y
        cosine = jnp.cos(phase)
        sinc = jnp.sinc(phase / jnp.pi)
        column = (-(a + g) * y * jnp.sin(phase)
                  + 1j * (g - a) * y * (cosine - sinc))
        q1 = cosine / jnp.linalg.norm(cosine)
        q2 = y * sinc
        for _ in range(2):
            q2 = q2 / jnp.linalg.norm(q2)
            q2 = q2 - q1 * jnp.vdot(q1, q2, precision=HIGHEST)
        q2 = q2 / jnp.linalg.norm(q2)
        residual = column
        for _ in range(2):
            residual = (residual - q1 * jnp.vdot(q1, residual, precision=HIGHEST)
                        - q2 * jnp.vdot(q2, residual, precision=HIGHEST))
        sigma = jnp.linalg.norm(residual)
        v_fit = a * jnp.exp(-1j * phase) + g * jnp.exp(1j * phase)
        return jnp.linalg.norm(v_fit) / (jnp.real(b) * sigma)

    return (jnp.real(beta) * jnp.abs(x[-1] - x[0]),
            jax.vmap(per_bin)(beta, alpha, gamma))
