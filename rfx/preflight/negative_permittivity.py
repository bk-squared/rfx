"""Notice for curved bodies whose permittivity is negative in the band."""
import warnings

import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.preflight._common import PreflightWarning, _fmt_freq, _fmt_len
from rfx.preflight._not_judged import not_judged
from rfx.preflight._subjects import finding_subjects


def warn_curved_negative_permittivity(self, entry, mat, cell_sizes) -> None:
    """Warn for a Sphere or Cylinder whose permittivity is negative between freq_max/10 and freq_max.

    The steps of the staircase resonate at negative permittivity, so the body absorbs the wrong
    power, and smoothing is refused for materials with poles. A pole map is not judged.
    """
    from rfx.materials.pole_map import is_map
    lorentz, debye = mat.lorentz_poles or (), mat.debye_poles or ()
    if not lorentz or any(is_map(pole) for pole in lorentz):
        return
    strengths = [getattr(pole.kappa, "si", pole.kappa) for pole in lorentz]
    declared = [mat.eps_r, *strengths, *(v for p in lorentz for v in (p.omega_0, p.delta)),
                *(v for p in debye for v in (p.delta_eps, p.tau))]
    if any(is_tracer(value) for value in declared):
        not_judged(None, "_validate_mesh_quality")
        return
    freqs = np.linspace(0.1, 1.0, 181) * float(self._freq_max)
    omega = 2.0 * np.pi * freqs
    eps = np.full(omega.shape, float(mat.eps_r), dtype=complex)
    for pole, kappa in zip(lorentz, strengths):
        eps += float(kappa) / (float(pole.omega_0)**2 - omega**2 + 2j * float(pole.delta) * omega)
    for pole in debye:
        eps += float(pole.delta_eps) / (1.0 + 1j * omega * float(pole.tau))
    negative = eps.real < 0.0
    if not negative.any():
        return
    shape = entry.shape
    across = [a for a in range(3) if "xyz"[a] != getattr(shape, "axis", None)]
    cells = float(shape.radius) / max(cell_sizes[a] for a in across)
    warnings.warn(
        PreflightWarning(
            f"Curved body of negative permittivity: '{entry.material_name}' "
            f"({type(shape).__name__}, radius {_fmt_len(float(shape.radius))} = {cells:.1f} cells) "
            f"has a permittivity down to {eps.real.min():.3g}, negative from "
            f"{_fmt_freq(freqs[negative][0])} to {_fmt_freq(freqs[negative][-1])}. The steps of the "
            "cell staircase resonate there and the body absorbs the wrong power, on fine meshes "
            "too: a sphere of permittivity -4.3 absorbed 2.5, 1.9 and 1.6 times the power that "
            "falls on its cross-section with 10, 14 and 20 cells in the radius, where Mie gives "
            "0.50. Refining shows that the value moves, but three meshes extrapolated still gave "
            "1.35. Take this power from a closed form or from a solver whose mesh follows the "
            'surface; see known limitations, "A curved body of negative permittivity absorbs '
            'the wrong power".',
            **finding_subjects(self, objects=(entry,)),
            code="mesh_resolution",
            source="_validate_mesh_quality",
        ),
        stacklevel=4,
    )
