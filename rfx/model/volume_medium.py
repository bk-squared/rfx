"""The volume medium that waves see, without wire and lumped stamps."""

import jax.numpy as jnp

from rfx.core.yee import CellComponents, edge_mean_components, entered_permeability, electric_cells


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


def largest_permeability(materials):
    """Upper bound over H directions, excluding magnetic walls and wire stamps."""
    values = magnetic_volumes(materials)
    if len(values) == 1:
        return entered_permeability(materials)
    return jnp.maximum(jnp.maximum(values[0], values[1]), values[2])


def wave_permittivity(materials):
    """Volume permittivity paired with the H samples for propagation bounds."""
    components = getattr(materials, "components", None)
    if components is None or not getattr(components, "smoothed_mu", False):
        return electric_cells(materials, "eps_r")
    return CellComponents(*volume_samples(components)[0])


def volume_eps_mu(materials):
    """Cell eps_r * mu_r of the volume medium (a lumped capacitor stamp is not a medium)."""
    eps, mu = wave_permittivity(materials), largest_permeability(materials)
    if isinstance(eps, CellComponents):
        return jnp.maximum(jnp.maximum(eps.x, eps.y), eps.z) * mu
    return eps * mu


def geometric_interface_components(eps, live, fallback, widths, *, high_wall: tuple[bool, bool, bool]):
    """Geometric cell-centre epsilon with PEC cells excluded by its opt-in rule.

    Both its numerator and live volume take the same dual-volume edge rule.
    NumPy retains this concrete geometric stage's float64 arithmetic; the
    caller casts its final tensor to the existing material dtype.
    """
    import numpy as np
    numerator = edge_mean_components(eps * live, high_wall=high_wall, cell_sizes=widths, array_module=np)
    denominator = edge_mean_components(live, high_wall=high_wall, cell_sizes=widths, array_module=np)
    out = []
    for num, den in zip(numerator, denominator):
        value = fallback.copy()
        np.divide(num, den, out=value, where=den > 0)
        out.append(value)
    return tuple(out)
