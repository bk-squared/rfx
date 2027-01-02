"""The volume medium that waves see, without wire and lumped stamps."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import eager_setup, is_tracer
from rfx.core.yee import EPS_0, CellComponents, edge_mean_components, entered_permeability, electric_cells


def pole_support(coupling):
    """An ADE row drives current only where its stored coupling is nonzero."""
    return tuple(jnp.any(v != 0, axis=0) for v in coupling)


class ElectricVolume(NamedTuple):
    """Unloaded E samples and the ADE rows in the step's component order."""

    eps: tuple
    sigma: tuple
    debye: tuple | None
    lorentz: tuple | None

    def support(self):
        for rows in (self.debye, self.lorentz):
            if rows is not None:
                yield pole_support(rows[-1])

    def pole_rows(self, component):
        """``(rates, coupling)`` of every stored row of one component."""
        for rows in (self.debye, self.lorentz):
            for *rates, coupling in zip(*(v[component] for v in rows)) if rows is not None else ():
                yield tuple(rates), coupling / EPS_0


def smoothed_volume(materials, *, pending=None, sigma=None):
    """Read the same edge law before port loading and after attachment to the run."""
    if pending is not None:
        return ElectricVolume(tuple(pending), getattr(pending, "sigma", None) or sigma,
                              *(getattr(pending, "poles", None) or (None, None)))
    c = getattr(materials, "components", None)
    if c is None or not (getattr(c, "has_tensor", False) or getattr(c, "smoothed_mu", False)):
        return None
    from rfx.model.thin_wire import scale_electric
    if c.tensor is not None and (c.tensor.inv_eps_smooth or
                                 (c.tensor.conformal_weights is not None and c.tensor.volume_eps is None)):
        return None
    eps, _ = volume_samples(c)
    factors = getattr(materials, "wire_factors", None)
    if c.tensor is not None and c.tensor.inv_eps is not None:
        eps = _unloaded(c.tensor.inv_eps, eps, factors, getattr(materials, "eps_r_lumped", None))
    return ElectricVolume(eps, c.sigma, *(
        (*rates, scale_electric(strength, factors, inverse=True)) if p else None
        for p in (c.debye, c.lorentz) for *rates, strength in (p.on_edges() if p else ((),),)))


def _unloaded(inverse, cells, factors, stamps):
    """The medium of a finished inverse: without the wire factor, and that of the cells at metal and lumped capacitors.

    A large capacitor leaves no digits for the medium under it, and in metal no field asks for one.
    """
    from rfx.boundaries.pec import PEC_INV_THRESHOLD
    from rfx.core.yee import lumped_components
    from rfx.model.thin_wire import wire_storage

    electric = (None,) * 3 if factors is None else factors.electric
    out = []
    for inv, cell, factor, stamp in zip(inverse, cells, electric, lumped_components(stamps)):
        inv = inv if factor is None else wire_storage(inv, factor)
        read = inv >= PEC_INV_THRESHOLD if stamp is None else (inv >= PEC_INV_THRESHOLD) & (stamp == 0)
        out.append(jnp.where(read, 1. / jnp.where(read, inv, 1.), cell))
    return tuple(out)


def volume_samples(components):
    """Read the diagonal before loading so even a large stamp cannot round away the medium."""
    tensor = components.tensor
    eps = components.eps if tensor is None else tensor.volume_eps or tensor.eps or components.eps
    return eps, components.mu


def magnetic_volumes(materials):
    """Permeability of the volume before wire stamps, on H samples when smoothed."""
    components = getattr(materials, "components", None)
    if components is not None and getattr(components, "smoothed_mu", False):
        return volume_samples(components)[1]
    return (getattr(materials, "mu_r", None),)


def require_nonmagnetic_volume(values):
    """Check the volume samples before a runner builds the electric-current monitor."""
    from rfx.errors import RfxUnsupported
    for value in values:
        if is_tracer(value):
            raise RfxUnsupported(
                "The current-moment monitor needs concrete mu_r to exclude magnetization current.")
        magnetic = np.asarray(value) != 1.
        if np.any(magnetic):
            idx = tuple(int(v[0]) for v in np.nonzero(magnetic))
            raise RfxUnsupported(
                f"the model has mu_r != 1 (first at cell {idx}). The current-moment "
                "monitor includes magnetization from wire and pin radius corrections "
                "only and requires a nonmagnetic volume.")


def largest_permeability(materials):
    """Upper bound over H directions, excluding magnetic walls and wire stamps."""
    values = magnetic_volumes(materials)
    if len(values) == 1:
        return entered_permeability(materials)
    return jnp.maximum(jnp.maximum(values[0], values[1]), values[2])


def wave_permittivity(materials):
    """Volume permittivity paired with the H samples for propagation bounds."""
    edges = smoothed_volume(materials)
    if edges is not None:
        return CellComponents(*edges.eps)
    return electric_cells(materials, "eps_r")


def volume_eps_mu(materials):
    """Cell eps_r * mu_r of the volume medium (a lumped capacitor stamp is not a medium)."""
    eps, mu = wave_permittivity(materials), largest_permeability(materials)

    def product(xp, eps, mu):
        if isinstance(eps, CellComponents):
            eps = xp.maximum(xp.maximum(eps.x, eps.y), eps.z)
        return eps * mu

    return eager_setup(product, eps, mu)


def geometric_interface_components(eps, live, fallback, widths, *, high_wall: tuple[bool, bool, bool]):
    """Geometric cell-centre epsilon with PEC cells excluded by its opt-in rule.

    Both its numerator and live volume take the same dual-volume edge rule.
    NumPy retains this concrete geometric stage's float64 arithmetic; the
    caller casts its final tensor to the existing material dtype.
    """
    numerator = edge_mean_components(eps * live, high_wall=high_wall, cell_sizes=widths, array_module=np)
    denominator = edge_mean_components(live, high_wall=high_wall, cell_sizes=widths, array_module=np)
    out = []
    for num, den in zip(numerator, denominator):
        value = fallback.copy()
        np.divide(num, den, out=value, where=den > 0)
        out.append(value)
    return tuple(out)
