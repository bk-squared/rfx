"""Two-dimensional auxiliary TF/SF field updates and Bloch phases."""

from __future__ import annotations

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import EPS_0
from rfx.core.yee import MU_0
from rfx.core.yee import MaterialArrays
from rfx.core.yee import component_h_materials
from rfx.sources.tfsf_2d import TFSF2DConfig
from rfx.sources.tfsf_2d import TFSF2DState
from rfx.sources.tfsf_2d import update_tfsf_2d_e
from rfx.sources.tfsf_2d import update_tfsf_2d_h
from rfx.stepping import pairs
from jax import lax
import jax.numpy as jnp
import numpy as np


def update_tfsf_2d(cfg: TFSF2DConfig, st: TFSF2DState,
                    dx: float, dt: float, t: float) -> TFSF2DState:
    """Advance 2D auxiliary grid by one full timestep (convenience)."""
    st = update_tfsf_2d_h(cfg, st, dx, dt)
    st = update_tfsf_2d_e(cfg, st, dx, dt, t)
    return st


def _tmxy_pairs(st):
    """Fields and absorber memories as pairs of real arrays with (re, im) last."""
    from rfx.sources.tfsf_2d import _AUX_CARRY_FIELDS
    real = lambda x: jnp.stack([jnp.real(x), jnp.imag(x)], axis=-1)
    return [(real(getattr(st, name)), real(rest))
            for name, rest in zip(_AUX_CARRY_FIELDS, st.remainder)]


def _tmxy_state(st, values):
    """Store pairs in the order of the carried fields."""
    from rfx.sources.tfsf_2d import _AUX_CARRY_FIELDS
    whole = [tuple(lax.complex(x[..., 0], x[..., 1]) for x in pair) for pair in values]
    return st._replace(remainder=tuple(rest for _, rest in whole),
                       **{name: head for name, (head, _) in zip(_AUX_CARRY_FIELDS, whole)})


def _tmxy_rotate(a, cfg, dx, sign):
    """Multiply by exp(sign * 1j * k_transverse * dx)."""
    xp = jnp if is_tracer(cfg.k_transverse) else np
    angle = cfg.k_transverse * dx
    turned = tuple(jnp.stack([-x[..., 1], x[..., 0]], axis=-1) for x in a)
    return pairs.add(pairs.mul(a, pairs.constant(xp.cos(angle))),
                     pairs.mul(turned, pairs.constant(sign * xp.sin(angle))))


def _tmxy_absorb(slope, memories, profiles, n):
    """Advance both absorber memories and correct the x difference in each absorber."""
    kept = []
    corrected = slope
    ends = ((slice(None, n), 1), (slice(-n, None), -1))
    for memory, (where, order), profile in zip(memories, ends, profiles):
        b, c, kappa = (_host(x)[::order, None, None] for x in (profile.b, profile.c, profile.kappa))
        b, c, stretch = (pairs.constant(x) for x in (b, c, 1.0 / kappa - 1.0))
        part = tuple(x[where] for x in slope)
        memory = pairs.add(pairs.mul(memory, b), pairs.mul(part, c))
        total = pairs.add(pairs.add(part, memory), pairs.mul(part, stretch))
        corrected = tuple(x.at[where].set(y) for x, y in zip(corrected, total))
        kept.append(memory)
    return corrected, kept


def _host(x):
    return x if is_tracer(x) else np.asarray(x, np.float64)


def _update_h_tmxy(cfg, st, dx, dt):
    """Advance Hz and inject a magnetic sheet without driving electric charge.

    The line keeps the rounding remainder of every field. In plain float32 the
    rounding leaves a slow field at the faces after the pulse, near 1e-6 of
    the peak at 60 degrees, and a finite record is then never source-free.
    """
    ey, ex, hz, *electric, lo, hi = _tmxy_pairs(st)
    dey = pairs.sub(tuple(jnp.pad(x[1:], ((0, 1), (0, 0), (0, 0))) for x in ey), ey)
    dex = pairs.sub(_tmxy_rotate(ex, cfg, dx, -1), ex)
    dey, (lo, hi) = _tmxy_absorb(dey, (lo, hi), (cfg.magnetic_lo, cfg.magnetic_hi), cfg.n_cpml)
    hz = pairs.add(hz, pairs.mul(pairs.sub(dex, dey), pairs.constant(dt / MU_0 / dx)))
    drive = cfg.src_amp * cfg.sheet[jnp.minimum(st.step, len(cfg.sheet) - 1)]
    sheet = jnp.zeros_like(hz[0]).at[cfg.src_x].set(jnp.stack([drive.real, drive.imag]))
    hz = pairs.add(hz, (sheet, jnp.zeros_like(sheet)))
    return _tmxy_state(st, [ey, ex, hz, *electric, lo, hi])


def _update_e_tmxy(cfg, st, dx, dt):
    """Advance Ex and Ey from the same half-step Hz. Only Ey sees x CPML."""
    ey, ex, hz, lo, hi, *magnetic = _tmxy_pairs(st)
    dhz_dy = pairs.sub(hz, _tmxy_rotate(hz, cfg, dx, 1))
    dhz_dx = pairs.sub(hz, tuple(jnp.pad(x[:-1], ((1, 0), (0, 0), (0, 0))) for x in hz))
    electric = cfg.magnetic_lo._replace(b=cfg.b_cpml, c=cfg.c_cpml, kappa=cfg.kappa_cpml)
    dhz_dx, (lo, hi) = _tmxy_absorb(dhz_dx, (lo, hi), (electric, electric), cfg.n_cpml)
    coeff = pairs.constant(dt / EPS_0 / dx)
    ex = pairs.add(ex, pairs.mul(dhz_dy, coeff))
    ey = pairs.sub(ey, pairs.mul(dhz_dx, coeff))
    return _tmxy_state(st, [ey, ex, hz, lo, hi, *magnetic])._replace(step=st.step + 1)


def _update_e_tez(cfg, st, dx, dt, t):
    """TEz E update: Ey += (dt/eps0)*(dHx/dz - dHz/dx) + source."""
    ey = st.ez_2d
    hx = st.hx_2d
    hz = st.hy_2d
    coeff_e = dt / EPS_0

    pconj = jnp.exp(1j * cfg.k_transverse * dx)
    dhx_dz = (hx - jnp.roll(hx, 1, axis=1) * pconj) / dx

    dhz_dx = (hz - jnp.concatenate([jnp.zeros((1, hz.shape[1]), hz.dtype), hz[:-1, :]], axis=0)) / dx

    ey = ey + coeff_e * (dhx_dz - dhz_dx)

    ey, psi_ez_xlo, psi_ez_xhi = _apply_cpml_e(cfg, st, dhz_dx, ey, -coeff_e)

    arg = (t - cfg.src_t0) / cfg.src_tau
    src_val = (cfg.src_amp
               * jnp.exp(-1j * 2.0 * jnp.pi * cfg.src_fcen * (t - cfg.src_t0))
               * jnp.exp(-(arg ** 2)))
    ey = ey.at[cfg.src_x, :].add(src_val)

    return st._replace(
        ez_2d=ey,
        psi_ez_xlo=psi_ez_xlo, psi_ez_xhi=psi_ez_xhi,
        step=st.step + 1,
    )


def _update_e_tmz(cfg, st, dx, dt, t):
    """TMz E update: Ez += (dt/eps0)*(dHy/dx - dHx/dy) + source."""
    ez = st.ez_2d
    hx, hy = st.hx_2d, st.hy_2d
    coeff_e = dt / EPS_0

    dhy_dx = (hy - jnp.concatenate([jnp.zeros((1, hy.shape[1]), hy.dtype), hy[:-1, :]], axis=0)) / dx

    pconj = jnp.exp(1j * cfg.k_transverse * dx)
    dhx_dy = (hx - jnp.roll(hx, 1, axis=1) * pconj) / dx

    ez = ez + coeff_e * (dhy_dx - dhx_dy)

    ez, psi_ez_xlo, psi_ez_xhi = _apply_cpml_e(cfg, st, dhy_dx, ez, coeff_e)

    arg = (t - cfg.src_t0) / cfg.src_tau
    src_val = (cfg.src_amp
               * jnp.exp(-1j * 2.0 * jnp.pi * cfg.src_fcen * (t - cfg.src_t0))
               * jnp.exp(-(arg ** 2)))
    ez = ez.at[cfg.src_x, :].add(src_val)

    return st._replace(
        ez_2d=ez,
        psi_ez_xlo=psi_ez_xlo, psi_ez_xhi=psi_ez_xhi,
        step=st.step + 1,
    )


def _update_h_tez(cfg, st, dx, dt):
    """TEz H update: Hx += (dt/mu0)*dEy/dz,  Hz -= (dt/mu0)*dEy/dx."""
    mu_abs = component_h_materials(MaterialArrays(None, None, 1.0), high_wall=(False, False, False))[0] * MU_0
    ey = st.ez_2d
    hx = st.hx_2d
    hz = st.hy_2d
    coeff_h = dt / mu_abs

    pshift = jnp.exp(-1j * cfg.k_transverse * dx)
    dey_dz = (jnp.roll(ey, -1, axis=1) * pshift - ey) / dx

    dey_dx = (jnp.concatenate([ey[1:, :], jnp.zeros((1, ey.shape[1]), ey.dtype)], axis=0) - ey) / dx

    hx = hx + coeff_h * dey_dz
    hz = hz - coeff_h * dey_dx

    hz, psi_hy_xlo, psi_hy_xhi = _apply_cpml_h(cfg, st, dey_dx, hz, -coeff_h)

    return st._replace(
        hx_2d=hx, hy_2d=hz,
        psi_hy_xlo=psi_hy_xlo, psi_hy_xhi=psi_hy_xhi,
    )


def _update_h_tmz(cfg, st, dx, dt):
    """TMz H update: Hx -= (dt/mu0)*dEz/dy,  Hy += (dt/mu0)*dEz/dx."""
    mu_abs = component_h_materials(MaterialArrays(None, None, 1.0), high_wall=(False, False, False))[0] * MU_0
    ez = st.ez_2d
    hx, hy = st.hx_2d, st.hy_2d
    coeff_h = dt / mu_abs

    pshift = jnp.exp(-1j * cfg.k_transverse * dx)
    dez_dy = (jnp.roll(ez, -1, axis=1) * pshift - ez) / dx

    dez_dx = (jnp.concatenate([ez[1:, :], jnp.zeros((1, ez.shape[1]), ez.dtype)], axis=0) - ez) / dx

    hx = hx - coeff_h * dez_dy
    hy = hy + coeff_h * dez_dx

    hy, psi_hy_xlo, psi_hy_xhi = _apply_cpml_h(cfg, st, dez_dx, hy, coeff_h)

    return st._replace(
        hx_2d=hx, hy_2d=hy,
        psi_hy_xlo=psi_hy_xlo, psi_hy_xhi=psi_hy_xhi,
    )


def _transverse_phase(cfg: TFSF2DConfig, n_trans: int, dx: float) -> jnp.ndarray:
    """Transverse Bloch phase exp(-j·k_y·y) to re-apply to the (complex,
    y-uniform) aux fields when injecting into the real 3D grid.

    ``k_y = cfg.k_transverse`` is 0 for normal incidence (this path is oblique
    only), giving phase = 1 and recovering the plain broadcast.
    """
    y = jnp.arange(n_trans, dtype=jnp.float32) * dx
    return jnp.exp(-1j * cfg.k_transverse * y)


def bloch_phase_tuple(cfg: TFSF2DConfig, dx: float) -> tuple:
    """Per-axis Bloch phase ``exp(-j·k_transverse·dx)`` for the 3D
    ``update_e``/``update_h`` on the transverse periodic axis.

    The transformed-frame 3D grid evolves the Bloch envelope ``P`` and must carry
    the SAME transverse phase on its periodic roll as the 2D-aux grid, on the axis
    matching ``cfg.transverse_axis`` (``y``=axis 1 for TMz, ``z``=axis 2 for TEz).
    All other axes are 1.0, unless an azimuth gives both transverse axes a phase.
    Pass the result as ``update_e/h(..., bloch=...)``.
    """
    from rfx.core.jax_utils import is_tracer
    if cfg.azimuth is not None:
        ky, kz = (jnp.exp(-1j * k * dx) for k in (cfg.azimuth.k_y, cfg.azimuth.k_z))
        if is_tracer(cfg.k_transverse):
            return jnp.ones_like(ky), ky, kz
        return 1.0 + 0j, complex(ky), complex(kz)
    ph = jnp.exp(-1j * cfg.k_transverse * dx)
    if is_tracer(cfg.k_transverse):
        one = jnp.ones_like(ph)
    else:
        ph, one = complex(ph), 1.0 + 0j
    if cfg.transverse_axis == "z":
        return (one, one, ph)
    return (one, ph, one)


def _apply_cpml_h(cfg, st, dez_dx, hy, coeff_h):
    """Apply CFS-CPML corrections to the x-derivative H component."""
    n = cfg.n_cpml

    b_lo = cfg.magnetic_lo.b[:, None]
    c_lo = cfg.magnetic_lo.c[:, None]
    k_lo = cfg.magnetic_lo.kappa[:, None]

    psi_hy_xlo = b_lo * st.psi_hy_xlo + c_lo * dez_dx[:n, :]
    hy = hy.at[:n, :].add(coeff_h * psi_hy_xlo)
    hy = hy.at[:n, :].add(coeff_h * (1.0 / k_lo - 1.0) * dez_dx[:n, :])

    b_hi = jnp.flip(cfg.magnetic_hi.b)[:, None]
    c_hi = jnp.flip(cfg.magnetic_hi.c)[:, None]
    k_hi = jnp.flip(cfg.magnetic_hi.kappa)[:, None]

    psi_hy_xhi = b_hi * st.psi_hy_xhi + c_hi * dez_dx[-n:, :]
    hy = hy.at[-n:, :].add(coeff_h * psi_hy_xhi)
    hy = hy.at[-n:, :].add(coeff_h * (1.0 / k_hi - 1.0) * dez_dx[-n:, :])

    return hy, psi_hy_xlo, psi_hy_xhi


def _apply_cpml_e(cfg, st, dhy_dx, ez, coeff_e):
    """Apply CFS-CPML corrections to the x-derivative E component."""
    n = cfg.n_cpml

    b_lo = cfg.b_cpml[:, None]
    c_lo = cfg.c_cpml[:, None]
    k_lo = cfg.kappa_cpml[:, None]

    psi_ez_xlo = b_lo * st.psi_ez_xlo + c_lo * dhy_dx[:n, :]
    ez = ez.at[:n, :].add(coeff_e * psi_ez_xlo)
    ez = ez.at[:n, :].add(coeff_e * (1.0 / k_lo - 1.0) * dhy_dx[:n, :])

    b_hi = jnp.flip(cfg.b_cpml)[:, None]
    c_hi = jnp.flip(cfg.c_cpml)[:, None]
    k_hi = jnp.flip(cfg.kappa_cpml)[:, None]

    psi_ez_xhi = b_hi * st.psi_ez_xhi + c_hi * dhy_dx[-n:, :]
    ez = ez.at[-n:, :].add(coeff_e * psi_ez_xhi)
    ez = ez.at[-n:, :].add(coeff_e * (1.0 / k_hi - 1.0) * dhy_dx[-n:, :])

    return ez, psi_ez_xlo, psi_ez_xhi


def _magnetic_sheet(cfg, dt):
    """Magnetic drive at the half steps for ``src_amp`` = 1, evaluated in float64 and rounded once."""
    last = int(np.ceil((cfg.src_t0 + 12.0 * cfg.src_tau) / dt))
    delay = (np.arange(last + 1) + 0.5) * dt - cfg.src_t0
    pulse = np.exp(-2j * np.pi * cfg.src_fcen * delay - (delay / cfg.src_tau) ** 2)
    pulse[-1] = 0.0
    return jnp.asarray(cfg.direction_sign * (EPS_0 / MU_0) ** 0.5 * pulse, jnp.complex64)
