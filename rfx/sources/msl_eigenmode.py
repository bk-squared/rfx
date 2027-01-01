"""Quasi-static impedance estimate for microstrip probe placement."""

import numpy as np


def hammerstad_jensen_z0_eps_eff(
    w: float, h: float, eps_r: float
) -> tuple[float, float]:
    """Simplified quasi-static, zero-thickness microstrip Z0 and ε_eff.

    The historical API name is retained. This piecewise approximation uses
    ``(1 + 12*h/w)**(-0.5)``; it is not the full Hammerstad–Jensen 1980
    model with geometry/material correction exponents. Agreement with this
    reference is not an absolute solver or port-accuracy bound. See
    ``docs/guides/msl_geometry_diagnostics.md`` for the comparison scope.
    """
    u = w / h
    eps_eff = (eps_r + 1.0) / 2.0 + (eps_r - 1.0) / 2.0 * (
        1.0 + 12.0 / u
    ) ** -0.5
    if u <= 1.0:
        z0 = (60.0 / np.sqrt(eps_eff)) * np.log(8.0 / u + u / 4.0)
    else:
        z0 = (
            120.0 * np.pi
            / (np.sqrt(eps_eff) * (u + 1.393 + 0.667 * np.log(u + 1.444)))
        )
    return float(z0), float(eps_eff)
