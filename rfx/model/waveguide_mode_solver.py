"""Rectangular-waveguide transverse mode solver + mode-profile algebra.

Pure-NumPy helpers extracted verbatim from ``waveguide_port.py``. They sit
**off** the FDTD/JAX autodiff tape (all float64 NumPy, run at port setup), so
they live in their own module to keep ``waveguide_port.py`` focused on port
setup / injection / S-parameter extraction.

Contents: the one-dimensional operators and eigenvectors of the two sides of
the guide (``_galerkin_stiffness_mass_1d``, ``_node_stiffness_mass_1d``,
``_axis_mode``), the areas of the field components (``_component_areas``) and
mode-profile algebra (``_orthonormalize_profile_arrays``,
``_scale_h_to_unit_cross``).
"""

from __future__ import annotations

import numpy as np


def _galerkin_stiffness_mass_1d(
    widths: np.ndarray, *, bc: str
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric finite-volume stiffness K and diagonal mass m for -d²/du².

    Galerkin / mixed-FV form of the 1-D operator on a cell-centred,
    possibly non-uniform mesh. Returns the SYMMETRIC stiffness ``K`` and the
    diagonal mass ``m = w`` separately so the generalized eigenproblem
    ``K φ = k² M φ`` can be symmetrized exactly:

        K[j, j±1] = -1/d_face   (d_face = ½(w[j]+w[j±1]))     -- symmetric
        K[j, j]   = Σ 1/d_face  (+ Dirichlet wall terms)
        m[j]      = w[j]

    bc="neumann"   : ∂φ/∂n = 0 at the walls (no wall flux; TE Hx).
    bc="dirichlet" : φ = 0 at the wall faces (ghost = -cell; TM Ez / Ex).
    """
    n = len(widths)
    w = np.asarray(widths, dtype=np.float64)
    K = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        if j > 0:
            d_left = 0.5 * (w[j - 1] + w[j])
            c = 1.0 / d_left
            K[j, j] += c
            K[j, j - 1] -= c
        elif bc == "dirichlet":
            K[j, j] += 2.0 / w[0]
        if j < n - 1:
            d_right = 0.5 * (w[j] + w[j + 1])
            c = 1.0 / d_right
            K[j, j] += c
            K[j, j + 1] -= c
        elif bc == "dirichlet":
            K[j, j] += 2.0 / w[-1]
    return K, w


def _node_stiffness_mass_1d(widths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stiffness and mass of -d²/du² on the nodes between two walls where the field is zero.

    The field lies on the ``n - 1`` inner nodes of ``n`` cells, its derivative on the cells between them.
    """
    w = np.asarray(widths, dtype=np.float64)
    off = -1.0 / w[1:-1]
    return (np.diag(1.0 / w[:-1] + 1.0 / w[1:]) + np.diag(off, 1) + np.diag(off, -1), 0.5 * (w[:-1] + w[1:]))


def _axis_mode(stiffness: np.ndarray, mass: np.ndarray, rank: int, shape: np.ndarray) -> tuple[float, np.ndarray]:
    """Eigenvalue and unit-mass eigenvector number ``rank`` of ``K x = k² M x`` on one side of a rectangular guide.

    ``K`` is tridiagonal with no zero beside its diagonal, so the eigenvalues are distinct and their order names the
    mode on any mesh: number ``rank`` changes sign ``rank`` times. ``shape``, the closed form, sets the sign only.
    """
    root = np.sqrt(mass)
    values, vectors = np.linalg.eigh(stiffness / root[:, None] / root[None, :])
    vector = vectors[:, rank] / root
    return max(float(values[rank]), 0.0), -vector if np.sum(mass * vector * shape) < 0.0 else vector


def _node_derivative(field: np.ndarray, widths: np.ndarray, axis: int) -> np.ndarray:
    """Derivative of cell-centred values on the lower node of each cell.

    The first node lies on the lower wall, where the derivative of a Neumann field is zero. The upper wall node is
    not in the array; its value is zero too.
    """
    w = np.asarray(widths, dtype=np.float64)
    values = np.moveaxis(np.asarray(field, dtype=np.float64), axis, 0)
    out = np.zeros_like(values)
    spacing = 0.5 * (w[:-1] + w[1:])
    out[1:] = np.diff(values, axis=0) / spacing.reshape((-1,) + (1,) * (values.ndim - 1))
    return np.moveaxis(out, 0, axis)


def _node_widths(widths: np.ndarray) -> np.ndarray:
    """Length each lower node stands for: half of the cell on either side, inside the walls."""
    w = np.asarray(widths, dtype=np.float64)
    out = 0.5 * w
    out[1:] += 0.5 * w[:-1]
    return out


def _component_areas(u_widths, v_widths, aperture_dA=None) -> tuple[np.ndarray, np.ndarray]:
    """Areas of a port's two transverse pairs, ``(E_u, H_v)`` and ``(E_v, H_u)``.

    E_u and H_v lie between the nodes along u and on them along v; E_v and H_u the other way round. A cell that
    ``aperture_dA`` drops has no area.
    """
    u = np.asarray(u_widths, dtype=np.float64)
    v = np.asarray(v_widths, dtype=np.float64)
    areas = u[:, None] * _node_widths(v)[None, :], _node_widths(u)[:, None] * v[None, :]
    if aperture_dA is None:
        return areas
    kept = np.asarray(aperture_dA) > 0.0
    return areas[0] * kept, areas[1] * kept


def _area_pair(dA) -> tuple[np.ndarray, np.ndarray]:
    return dA if isinstance(dA, tuple) else (dA, dA)


def _orthonormalize_profile_arrays(
    ey: np.ndarray,
    ez: np.ndarray,
    hy: np.ndarray,
    hz: np.ndarray,
    dA: np.ndarray | tuple[np.ndarray, np.ndarray],
    previous: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormalize one stored profile against previous profiles.

    ``dA`` is one area for all components, or the pair of :func:`_component_areas`.
    """
    area_u, area_v = _area_pair(dA)
    ey = np.asarray(ey, dtype=np.float64).copy()
    ez = np.asarray(ez, dtype=np.float64).copy()
    hy = np.asarray(hy, dtype=np.float64).copy()
    hz = np.asarray(hz, dtype=np.float64).copy()
    for pey, pez, phy, phz in previous:
        c_prev = float(np.sum(pey * phz * area_u - pez * phy * area_v))
        if abs(c_prev) <= 1e-30:
            continue
        proj = float(np.sum(ey * phz * area_u - ez * phy * area_v)) / c_prev
        ey -= proj * pey
        ez -= proj * pez
        hy -= proj * phy
        hz -= proj * phz
    c_self = float(np.sum(ey * hz * area_u - ez * hy * area_v))
    if abs(c_self) <= 1e-30:
        raise ValueError("Cannot normalize waveguide mode with zero self-overlap")
    scale = np.sqrt(abs(c_self))
    return ey / scale, ez / scale, hy / scale, hz / scale


def _scale_h_to_unit_cross(
    ey: np.ndarray,
    ez: np.ndarray,
    hy: np.ndarray,
    hz: np.ndarray,
    dA: np.ndarray | tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Scale stored H templates so ∫(e×h)·n dA is unity."""
    area_u, area_v = _area_pair(dA)
    c_self = float(np.sum(ey * hz * area_u - ez * hy * area_v))
    if abs(c_self) <= 1e-30:
        return hy, hz
    return hy / c_self, hz / c_self
