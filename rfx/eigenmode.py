"""Numerical eigenmode solver for rectangular waveguide cross-sections.

Without material arrays the solver uses analytical vacuum modes. With
uniform material arrays it solves the TE and TM scalar eigenproblems on
the cross-section using SciPy. Both paths assume PEC walls.

This is a one-time precomputation (SciPy/NumPy, not JAX).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackError, eigsh

from rfx.model.waveguide_modes import _te_mode_profiles, _tm_mode_profiles
from rfx.sources.waveguide_port import cutoff_frequency, C0_LOCAL


class WaveguideMode(NamedTuple):
    """A single waveguide eigenmode on the cross-section grid.

    Attributes
    ----------
    ey_profile : ndarray, shape (nu, nv)
        Transverse E-field, first local axis component.
    ez_profile : ndarray, shape (nu, nv)
        Transverse E-field, second local axis component.
    hy_profile : ndarray, shape (nu, nv)
        Transverse H-field, first local axis component.
    hz_profile : ndarray, shape (nu, nv)
        Transverse H-field, second local axis component.
    beta : ndarray, shape (n_freqs,)
        Propagation constant at each frequency. Real above cutoff,
        imaginary (stored as complex) below cutoff.
    f_cutoff : float
        Cutoff frequency in Hz.
    mode_type : str
        ``"TE"`` or ``"TM"``.
    mode_indices : tuple[int, int]
        ``(m, n)`` mode indices.
    """
    ey_profile: np.ndarray
    ez_profile: np.ndarray
    hy_profile: np.ndarray
    hz_profile: np.ndarray
    beta: np.ndarray
    f_cutoff: float
    mode_type: str
    mode_indices: tuple[int, int]


def _compute_beta_numpy(freqs: np.ndarray, f_cutoff: float,
                        eps_r: float = 1.0, mu_r: float = 1.0,
                        ) -> np.ndarray:
    """Use the cutoff in the medium, with an exact zero at f_cutoff."""
    beta_sq = eps_r * mu_r * (2 * np.pi / C0_LOCAL)**2 * (freqs - f_cutoff) * (freqs + f_cutoff)
    result = np.zeros_like(beta_sq, dtype=complex)
    above = beta_sq >= 0
    result[above] = np.sqrt(beta_sq[above])
    result[~above] = 1j * np.sqrt(-beta_sq[~above])
    return result


def _analytical_modes(a: float, b: float, dx: float,
                      freqs: np.ndarray, n_modes: int,
                      ) -> list[WaveguideMode]:
    """Enumerate the lowest n_modes analytical modes for a uniform fill.

    Sorts all TE and TM modes by cutoff frequency and returns the first
    ``n_modes``.
    """
    ny = max(1, int(round(a / dx)))
    nz = max(1, int(round(b / dx)))
    y_coords = np.linspace(0.5 * dx, a - 0.5 * dx, ny)
    z_coords = np.linspace(0.5 * dx, b - 0.5 * dx, nz)

    candidates: list[tuple[float, str, int, int]] = []

    max_m = max(2 * n_modes, 5)
    max_n = max(2 * n_modes, 5)
    for m in range(0, max_m + 1):
        for n in range(0, max_n + 1):
            if m == 0 and n == 0:
                continue
            fc = cutoff_frequency(a, b, m, n)
            candidates.append((fc, "TE", m, n))
    for m in range(1, max_m + 1):
        for n in range(1, max_n + 1):
            fc = cutoff_frequency(a, b, m, n)
            candidates.append((fc, "TM", m, n))

    candidates.sort(key=lambda x: x[0])

    modes: list[WaveguideMode] = []
    for fc, mode_type, m, n in candidates[:n_modes]:
        if mode_type == "TE":
            ey, ez, hy, hz = _te_mode_profiles(a, b, m, n, y_coords, z_coords)
        else:
            ey, ez, hy, hz = _tm_mode_profiles(a, b, m, n, y_coords, z_coords)

        beta = _compute_beta_numpy(freqs, fc)

        modes.append(WaveguideMode(
            ey_profile=ey,
            ez_profile=ez,
            hy_profile=hy,
            hz_profile=hz,
            beta=beta,
            f_cutoff=fc,
            mode_type=mode_type,
            mode_indices=(m, n),
        ))

    return modes


def _build_laplacian_2d_neumann(ny: int, nz: int, dy: float, dz: float,
                                 eps: np.ndarray | None = None,
                                 ) -> sparse.csr_matrix:
    """2D negative Laplacian with Neumann BC (for TE / Hx scalar problem).

    Solves: -div(1/eps * grad(Hx)) = lambda * Hx  (TE modes)

    When eps is uniform this reduces to the standard 5-point Laplacian.
    For inhomogeneous eps, the finite-difference stencil incorporates
    the spatially varying permittivity.

    Parameters
    ----------
    ny, nz : int
        Grid dimensions.
    dy, dz : float
        Cell sizes.
    eps : ndarray (ny, nz) or None
        Relative permittivity. None means uniform eps_r=1.

    Returns
    -------
    L : sparse matrix (ny*nz, ny*nz)
        The operator matrix.
    """
    N = ny * nz

    def idx(i, j):
        return i * nz + j

    rows, cols, vals = [], [], []

    for i in range(ny):
        for j in range(nz):
            k = idx(i, j)
            diag_val = 0.0

            if i > 0:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i - 1, j])
                else:
                    eps_face = 1.0
                w = eps_face / (dy * dy)
                rows.append(k)
                cols.append(idx(i - 1, j))
                vals.append(-w)
                diag_val += w

            if i < ny - 1:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i + 1, j])
                else:
                    eps_face = 1.0
                w = eps_face / (dy * dy)
                rows.append(k)
                cols.append(idx(i + 1, j))
                vals.append(-w)
                diag_val += w

            if j > 0:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i, j - 1])
                else:
                    eps_face = 1.0
                w = eps_face / (dz * dz)
                rows.append(k)
                cols.append(idx(i, j - 1))
                vals.append(-w)
                diag_val += w

            if j < nz - 1:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i, j + 1])
                else:
                    eps_face = 1.0
                w = eps_face / (dz * dz)
                rows.append(k)
                cols.append(idx(i, j + 1))
                vals.append(-w)
                diag_val += w

            rows.append(k)
            cols.append(k)
            vals.append(diag_val)

    return sparse.csr_matrix((vals, (rows, cols)), shape=(N, N))


def _build_laplacian_2d_dirichlet(ny: int, nz: int, dy: float, dz: float,
                                   eps: np.ndarray | None = None,
                                   ) -> sparse.csr_matrix:
    """2D negative Laplacian with Dirichlet BC (for TM / Ex scalar problem).

    Solves: -div(1/eps * grad(Ex)) = lambda * Ex  with Ex=0 on boundary.

    Samples lie at cell centres, with the PEC wall halfway to the ghost
    centre. An odd ghost reflection enforces zero field at that wall:
    each missing face contributes 2/(eps_cell*d_axis**2) to the diagonal.
    Interior faces retain the harmonic inverse-permittivity coefficient.
    """
    N = ny * nz

    def idx(i, j):
        return i * nz + j

    rows, cols, vals = [], [], []

    for i in range(ny):
        for j in range(nz):
            k = idx(i, j)
            diag_val = 0.0

            if i > 0:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i - 1, j])
                else:
                    eps_face = 1.0
                w = eps_face / (dy * dy)
                rows.append(k)
                cols.append(idx(i - 1, j))
                vals.append(-w)
                diag_val += w
            else:
                if eps is not None:
                    eps_face = 1.0 / eps[i, j]
                else:
                    eps_face = 1.0
                diag_val += 2.0 * eps_face / (dy * dy)

            if i < ny - 1:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i + 1, j])
                else:
                    eps_face = 1.0
                w = eps_face / (dy * dy)
                rows.append(k)
                cols.append(idx(i + 1, j))
                vals.append(-w)
                diag_val += w
            else:
                if eps is not None:
                    eps_face = 1.0 / eps[i, j]
                else:
                    eps_face = 1.0
                diag_val += 2.0 * eps_face / (dy * dy)

            if j > 0:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i, j - 1])
                else:
                    eps_face = 1.0
                w = eps_face / (dz * dz)
                rows.append(k)
                cols.append(idx(i, j - 1))
                vals.append(-w)
                diag_val += w
            else:
                if eps is not None:
                    eps_face = 1.0 / eps[i, j]
                else:
                    eps_face = 1.0
                diag_val += 2.0 * eps_face / (dz * dz)

            if j < nz - 1:
                if eps is not None:
                    eps_face = 2.0 / (eps[i, j] + eps[i, j + 1])
                else:
                    eps_face = 1.0
                w = eps_face / (dz * dz)
                rows.append(k)
                cols.append(idx(i, j + 1))
                vals.append(-w)
                diag_val += w
            else:
                if eps is not None:
                    eps_face = 1.0 / eps[i, j]
                else:
                    eps_face = 1.0
                diag_val += 2.0 * eps_face / (dz * dz)

            rows.append(k)
            cols.append(k)
            vals.append(diag_val)

    return sparse.csr_matrix((vals, (rows, cols)), shape=(N, N))


def _scalar_eigenmodes_to_vector(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    ny: int, nz: int,
    dy: float, dz: float,
    mode_type: str,
    a: float, b: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Convert scalar eigenmodes to transverse (Ey, Ez, Hy, Hz) profiles.

    For propagation along x, use the rotated transverse gradient of Hx
    for TE modes and the transverse gradient of Ex for TM modes.

    Boundary gradients use centred differences with odd TM and even TE ghost
    reflections at the physical wall. Singleton-axis derivatives are zero.

    Then H_t for forward propagation: hy = -ez, hz = ey (same as analytical).

    Returns list of (ey, ez, hy, hz, eigenvalue) tuples.
    """
    results = []
    n_modes = len(eigenvalues)

    for idx in range(n_modes):
        eigenvalue = eigenvalues[idx]
        psi = eigenvectors[:, idx].reshape(ny, nz)

        if mode_type == "TE":
            dpsi_dy = np.zeros_like(psi)
            dpsi_dz = np.zeros_like(psi)

            dpsi_dy[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2 * dy)
            if ny > 1:
                dpsi_dy[0, :] = (psi[1, :] - psi[0, :]) / (2 * dy)
                dpsi_dy[-1, :] = (psi[-1, :] - psi[-2, :]) / (2 * dy)

            dpsi_dz[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2 * dz)
            if nz > 1:
                dpsi_dz[:, 0] = (psi[:, 1] - psi[:, 0]) / (2 * dz)
                dpsi_dz[:, -1] = (psi[:, -1] - psi[:, -2]) / (2 * dz)

            ey = -dpsi_dz
            ez = dpsi_dy

        else:
            dpsi_dy = np.zeros_like(psi)
            dpsi_dz = np.zeros_like(psi)

            dpsi_dy[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2 * dy)
            if ny > 1:
                dpsi_dy[0, :] = (psi[1, :] + psi[0, :]) / (2 * dy)
                dpsi_dy[-1, :] = -(psi[-2, :] + psi[-1, :]) / (2 * dy)

            dpsi_dz[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2 * dz)
            if nz > 1:
                dpsi_dz[:, 0] = (psi[:, 1] + psi[:, 0]) / (2 * dz)
                dpsi_dz[:, -1] = -(psi[:, -2] + psi[:, -1]) / (2 * dz)

            ey = dpsi_dy
            ez = dpsi_dz

        hy = -ez.copy()
        hz = ey.copy()

        power = np.sum(ey**2 + ez**2) * dy * dz
        if power > 1e-30:
            norm = np.sqrt(power)
            ey = ey / norm
            ez = ez / norm
            hy = hy / norm
            hz = hz / norm

        results.append((ey, ez, hy, hz, eigenvalue))

    return results


def _uniform_material(name: str, values: np.ndarray | None, shape: tuple[int, int]) -> float:
    """Read a constant relative material parameter without averaging interfaces."""
    if values is None:
        return 1.0
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match grid {shape}")
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(array) & (array > 0)):
        raise ValueError(f"{name} must be finite and positive")
    if np.any(array != array[0, 0]):
        reason = ("the scalar TM operator cannot enforce dielectric interface conditions"
                  if name == "eps_cross" else
                  "the scalar operators do not include spatially varying permeability")
        raise ValueError(f"Non-uniform {name} is unsupported because {reason}")
    return float(array[0, 0])


def _numerical_modes(a: float, b: float, dx: float,
                     freqs: np.ndarray, n_modes: int,
                     eps_cross: np.ndarray | None,
                     mu_cross: np.ndarray | None,
                     ) -> list[WaveguideMode]:
    """Both scalar operators give lambda = kc²/eps_r for a uniform fill.

    The Neumann null field is constant. Positive TE modes are orthogonal
    to it. Keep vectors closer to that orthogonal subspace than to the
    constants, independent of the guide size and eigenvalue roundoff.
    The Dirichlet TM problem has no such null field.
    """
    ny = max(1, int(round(a / dx)))
    nz = max(1, int(round(b / dx)))
    dy = a / ny
    dz = b / nz
    eps_r = _uniform_material("eps_cross", eps_cross, (ny, nz))
    mu_r = _uniform_material("mu_cross", mu_cross, (ny, nz))
    eps = np.full((ny, nz), eps_r) if eps_cross is not None else None

    n_request = max(1, min(n_modes + 4, ny * nz - 1))
    all_modes: list[WaveguideMode] = []
    for family, builder, extra in (
        ("TE", _build_laplacian_2d_neumann, 1),
        ("TM", _build_laplacian_2d_dirichlet, 0),
    ):
        count = min(n_request + extra, ny * nz - 1)
        if count < 1:
            continue
        operator = builder(ny, nz, dy, dz, eps)
        try:
            values, vectors = eigsh(operator, k=count, which="SM")
        except ArpackError as exc:
            raise RuntimeError(
                f"{family} eigenmode solve failed for cross-section {ny} x {nz}, "
                f"k={count}: {exc}"
            ) from exc

        valid = values > 0
        if family == "TE":
            constant_energy = vectors.sum(axis=0)**2 / vectors.shape[0]
            valid &= 2 * constant_energy < np.sum(vectors**2, axis=0)
        profiles = _scalar_eigenmodes_to_vector(
            values[valid], vectors[:, valid], ny, nz, dy, dz, family, a, b
        )
        for ey, ez, hy, hz, eigenvalue in profiles:
            fc = C0_LOCAL * np.sqrt(eigenvalue / mu_r) / (2 * np.pi)
            all_modes.append(WaveguideMode(
                ey_profile=ey,
                ez_profile=ez,
                hy_profile=hy,
                hz_profile=hz,
                beta=_compute_beta_numpy(freqs, fc, eps_r, mu_r),
                f_cutoff=fc,
                mode_type=family,
                mode_indices=_identify_mode_indices(eps_r * eigenvalue, a, b, ny, nz, family),
            ))

    return _order_numerical_modes(all_modes)[:n_modes]


def _order_numerical_modes(modes: list[WaveguideMode]) -> list[WaveguideMode]:
    """Order cutoff ties by family and identified indices before truncation.

    Each group is anchored at its smallest kc^2; members differ from that
    anchor by at most 1e-9 of it. TE precedes TM, then indices ascend.
    """
    by_cutoff = sorted(modes, key=lambda mode: mode.f_cutoff)
    ordered = []
    start = 0
    while start < len(by_cutoff):
        anchor_squared = by_cutoff[start].f_cutoff**2
        end = start + 1
        while end < len(by_cutoff):
            relative_gap = (by_cutoff[end].f_cutoff**2 - anchor_squared) / anchor_squared
            if relative_gap > 1e-9:
                break
            end += 1
        ordered.extend(sorted(
            by_cutoff[start:end],
            key=lambda mode: (mode.mode_type != "TE", mode.mode_indices),
        ))
        start = end
    return ordered


def _identify_mode_indices(kc_sq: float, a: float, b: float, ny: int, nz: int,
                           mode_type: str) -> tuple[int, int]:
    """(m, n) whose eigenvalue on this grid is nearest ``kc_sq``.

    A sine or cosine sampled at the cell centres is an exact eigenvector of
    the five-point operator, with
    kc^2 = (2 sin(m pi / 2 ny) / dy)^2 + (2 sin(n pi / 2 nz) / dz)^2.
    TM needs m, n >= 1. TE allows one zero index. Modes whose eigenvalues
    agree within 1e-9 all get the lowest indices of their group.
    """
    first = 1 if mode_type == "TM" else 0
    m = np.arange(first, ny + first)
    n = np.arange(first, nz + first)
    table = ((2 * ny / a * np.sin(m * np.pi / (2 * ny)))[:, None]**2
             + (2 * nz / b * np.sin(n * np.pi / (2 * nz)))[None, :]**2)
    distance = np.abs(table - kc_sq)
    if not first:
        distance[0, 0] = np.inf
    row, column = np.argwhere(distance <= distance.min() + 1e-9 * kc_sq)[0]
    return int(m[row]), int(n[column])


def solve_waveguide_modes(
    a: float,
    b: float,
    dx: float,
    freqs: np.ndarray,
    n_modes: int = 1,
    eps_cross: np.ndarray | None = None,
    mu_cross: np.ndarray | None = None,
) -> list[WaveguideMode]:
    """Solve for the lowest eigenmodes of a rectangular waveguide cross-section.

    Parameters
    ----------
    a : float
        Waveguide width (metres), along the first transverse axis.
    b : float
        Waveguide height (metres), along the second transverse axis.
    dx : float
        Cell size (metres).
    freqs : array_like, shape (n_freqs,)
        Frequency points at which to evaluate the propagation constant.
    n_modes : int
        Number of lowest-cutoff modes to return.
    eps_cross : ndarray, shape (ny, nz), optional
        Uniform relative permittivity. ``None`` means eps_r = 1.
    mu_cross : ndarray, shape (ny, nz), optional
        Uniform relative permeability. ``None`` means mu_r = 1.

    Raises
    ------
    ValueError
        Material arrays must match the grid and contain a single real,
        finite, positive value. The scalar solver cannot model material
        interfaces across the guide.

    Returns
    -------
    modes : list[WaveguideMode]
        The ``n_modes`` lowest-cutoff eigenmodes, sorted by cutoff frequency.
        On the numerical path, kc^2 values within relative 1e-9 of the
        smallest value in each tie group are ordered TE before TM, then
        by identified mode indices, before selecting ``n_modes``.
        The eigensolver's basis within a degenerate family remains arbitrary.
    """
    freqs = np.asarray(freqs, dtype=np.float64)

    if eps_cross is None and mu_cross is None:
        return _analytical_modes(a, b, dx, freqs, n_modes)
    else:
        return _numerical_modes(a, b, dx, freqs, n_modes, eps_cross, mu_cross)
