"""Private working-precision electric loss coefficients."""

from rfx._internal import _realized
from rfx.core.yee import (
    EPS_0, component_e_materials, e_coeffs_eps_r_units, si_value_eps_r_grad,
)


def _a_cb_eps_r_units(eps_r, sigma, dt):
    x, cb = e_coeffs_eps_r_units(eps_r, sigma, dt)
    return (2.0 * x) / (1.0 + x), cb


def _a_cb_inv_eps_r_units(inv, sigma, dt):
    x, cb = e_coeffs_eps_r_units(inv, sigma, dt, inverse=True)
    return (2.0 * x) / (1.0 + x), cb


def _a_cb_si(eps_r, sigma, dt):
    eps = eps_r * EPS_0
    x = sigma * dt / (2.0 * eps)
    return (2.0 * x) / (1.0 + x), (dt / eps) / (1.0 + x)


def _a_cb_inv_si(inv, sigma, dt):
    inv_eps0 = 1.0 / EPS_0
    x = 0.5 * sigma * dt * inv * inv_eps0
    return (2.0 * x) / (1.0 + x), (dt * inv * inv_eps0) / (1.0 + x)


def _electric_loss_coeffs(eps_r, sigma, dt):
    """Return a/Cb with SI primals and dimensionless coefficient tangents."""
    return si_value_eps_r_grad(_a_cb_si, _a_cb_eps_r_units, eps_r, sigma, dt)


def _inverse_electric_loss_coeffs(inv, sigma, dt):
    """Return a/Cb without reconstructing epsilon on frozen PEC edges."""
    return si_value_eps_r_grad(_a_cb_inv_si, _a_cb_inv_eps_r_units, inv, sigma, dt)


def _component_loss_coeffs(e_materials, dt):
    pairs = [_electric_loss_coeffs(e, s, dt) for e, s in zip(*e_materials)]
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def _material_loss_coeffs(materials, dt, periodic=(False, False, False), *,
                          cell_sizes=None, high_wall):
    eps, sig = ((materials.components.eps_update, materials.components.sigma_update)
                if materials.components is not None else component_e_materials(
                    materials, periodic,
                    **({} if cell_sizes is None else dict(cell_sizes=cell_sizes)),
                    high_wall=high_wall))
    if _realized.ACTIVE is not None:
        eps, sig = _realized.electric(materials, eps, sig, "yee.E", periodic=periodic)
    return _component_loss_coeffs((eps, sig), dt)
