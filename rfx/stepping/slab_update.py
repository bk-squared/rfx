"""Pole coefficients and absorber frame of one x slab."""
from __future__ import annotations

from rfx.materials.debye import DebyeCoeffs
from rfx.materials.debye import debye_e_coeffs
from rfx.materials.lorentz import lorentz_e_coeffs
from rfx.stepping.slab import fill_pole_rows


def slab_dispersion_coeffs(coeffs, e_materials, dt, nx_per, nx, rank=None):
    """Finish ADE E coefficients from the shared edge means."""
    if isinstance(coeffs, DebyeCoeffs):
        full = debye_e_coeffs(e_materials, dt, coeffs.relax, coeffs.beta, coeffs.box)
    else:
        full = lorentz_e_coeffs(e_materials, dt, coeffs.damping, coeffs.restoring, coeffs.c, coeffs.box)
    return _pad_slab_dispersion_coeffs(full, dt, nx_per, nx, rank)


def _pad_slab_dispersion_coeffs(coeffs, dt, nx_per, nx, rank=None):
    return fill_pole_rows(coeffs, dt, nx_per, nx, rank=rank)


def cpml_slab_frame(shape, ghost, pad_x):
    """The last rank's physical x end is static on every rank."""
    return {"x": (ghost, shape[0] - ghost - pad_x)}


def cpml_absorbing_faces(grid):
    """Select the realized absorbing faces of the global model."""
    from rfx.boundaries.depths import grid_face_depths
    return tuple(face.name for face in grid_face_depths(grid) if face.realized > 0)
