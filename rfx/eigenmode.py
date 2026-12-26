"""Numerical eigenmode solver for rectangular waveguide cross-sections.

Without material arrays the solver uses analytical vacuum modes. With
uniform material arrays it lists the exact TE and TM modes of the
five-point scalar operator on the cross-section grid. Both paths assume PEC walls.

This is a one-time precomputation (NumPy, not JAX).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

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


def _grid_mode_profiles(mode_type: str, m: int, n: int, ny: int, nz: int, dy: float, dz: float,
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transverse (Ey, Ez, Hy, Hz) of one mode at the cell centres, with unit integral of Ey^2 + Ez^2.

    The scalar field (Hx = cos cos for TE, Ex = sin sin for TM) sampled at the cell centres is an exact eigenvector
    of the five-point operator between PEC walls half a cell outside. Its centred differences are the products below:
    the wavenumber m pi / a of the continuum becomes sin(m pi / ny) / dy, which is zero across a single cell.
    """
    phase_y = (np.arange(ny)[:, None] + 0.5) * np.pi * m / ny
    phase_z = (np.arange(nz)[None, :] + 0.5) * np.pi * n / nz
    ky = np.sin(m * np.pi / ny) / dy if m < ny else 0.0
    kz = np.sin(n * np.pi / nz) / dz if n < nz else 0.0
    if mode_type == "TE":
        ey = -kz * np.cos(phase_y) * np.sin(phase_z)
        ez = ky * np.sin(phase_y) * np.cos(phase_z)
    else:
        ey = ky * np.cos(phase_y) * np.sin(phase_z)
        ez = kz * np.sin(phase_y) * np.cos(phase_z)
    norm = np.sqrt(np.sum(ey**2 + ez**2) * dy * dz)
    ey, ez = ey / norm, ez / norm
    return ey, ez, -ez, ey.copy()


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
    """The lowest modes of the five-point operator in a uniform fill, each named by its own indices.

    Mode (m, n) has kc^2 = (2 sin(m pi / 2 ny) / dy)^2 + (2 sin(n pi / 2 nz) / dz)^2. TM needs m, n >= 1 and TE
    allows one zero index. Only modes with a transverse field on the grid are listed.
    """
    ny = max(1, int(round(a / dx)))
    nz = max(1, int(round(b / dx)))
    dy, dz = a / ny, b / nz
    eps_r = _uniform_material("eps_cross", eps_cross, (ny, nz))
    mu_r = _uniform_material("mu_cross", mu_cross, (ny, nz))

    m, n = np.arange(ny + 1), np.arange(nz + 1)
    kc_sq = (2 * np.sin(m * np.pi / (2 * ny)) / dy)[:, None]**2 + (2 * np.sin(n * np.pi / (2 * nz)) / dz)[None, :]**2
    varies = (m % ny != 0)[:, None] | (n % nz != 0)[None, :]
    held = {"TE": varies & (m < ny)[:, None] & (n < nz)[None, :],
            "TM": varies & (m > 0)[:, None] & (n > 0)[None, :]}
    cutoffs = np.sort(np.concatenate([kc_sq[held["TE"]], kc_sq[held["TM"]]]))
    if not cutoffs.size:
        return []
    highest = cutoffs[min(max(n_modes, 1), cutoffs.size) - 1] * (1 + 1e-8)

    modes = []
    for family, mask in held.items():
        for row, column in np.argwhere(mask & (kc_sq <= highest)):
            ey, ez, hy, hz = _grid_mode_profiles(family, row, column, ny, nz, dy, dz)
            fc = C0_LOCAL * np.sqrt(kc_sq[row, column] / (eps_r * mu_r)) / (2 * np.pi)
            modes.append(WaveguideMode(
                ey_profile=ey,
                ez_profile=ez,
                hy_profile=hy,
                hz_profile=hz,
                beta=_compute_beta_numpy(freqs, fc, eps_r, mu_r),
                f_cutoff=fc,
                mode_type=family,
                mode_indices=(int(row), int(column)),
            ))
    return _order_numerical_modes(modes)[:n_modes]


def _order_numerical_modes(modes: list[WaveguideMode]) -> list[WaveguideMode]:
    """Order cutoff ties by family and mode indices before truncation.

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
        by mode indices, before selecting ``n_modes``. Each mode is one
        (m, n) field, also where several share a cutoff.
    """
    freqs = np.asarray(freqs, dtype=np.float64)

    if eps_cross is None and mu_cross is None:
        return _analytical_modes(a, b, dx, freqs, n_modes)
    else:
        return _numerical_modes(a, b, dx, freqs, n_modes, eps_cross, mu_cross)
