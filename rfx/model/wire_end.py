"""Static end correction for a round wire on a rectangular Yee lattice."""

from functools import lru_cache
import math

import numpy as np


_LENGTH = 12
_SIDE = _LENGTH + 1
_AXIS = _SIDE + 2


def lattice_radius(u, v):
    return math.exp(-np.euler_gamma) * math.hypot(u, v) / 4


def radial_factor(radius, u, v, length, dual):
    ratio = dual / length
    r0 = lattice_radius(u, v)
    return 1 + math.log(max(1., r0 / radius)) * ratio / (2 * math.atan(ratio))


def _round_capacitance(length, radius):
    """Integrate the round-wire potential over constant line-charge panels."""
    from scipy.linalg import solve_toeplitz

    n = _LENGTH * 8
    width = length / n
    ends = (np.arange(n + 1) - .5) * width
    potential = np.diff(np.arcsinh(ends / radius)) / (4 * math.pi * width)
    return solve_toeplitz(potential, np.ones(n)).sum()


@lru_cache(maxsize=128)
def _potential(u, v, t):
    """Infinite lattice Green matrix on the axis and two pairs of radial neighbours.

    The inverse Laplacian integrates the product of the three discrete
    heat kernels over positive time. Opposite neighbours have equal charge.
    """
    from scipy.special import ive

    g = np.array([v*t/u, u*t/v, u*v/t])
    log_time = np.linspace(-16, 20, 1201)
    time = np.exp(log_time) / max(g)
    x, y, z = (ive(np.arange(n)[:, None], 2 * w * time) for n, w in zip((3, 3, _AXIS), g))
    weights = time * (log_time[1] - log_time[0])
    weights[[0, -1]] *= .5
    tail = 2 / math.sqrt(time[-1] * np.prod(g) * (4 * math.pi)**3)

    def green(i, j):
        return z @ (weights * x[i] * y[j]) + tail

    axis = np.arange(-1, _SIDE + 1)
    side = np.arange(_SIDE)
    aa = abs(axis[:, None] - axis)
    ab = abs(axis[:, None] - side)
    bb = abs(side[:, None] - side)
    center = green(0, 0)
    px, py, xy = green(1, 0)[ab], green(0, 1)[ab], green(1, 1)[bb]
    return np.block([[center[aa], 2*px, 2*py],
                     [px.T, (center + green(2, 0))[bb], 2*xy],
                     [py.T, 2*xy, (center + green(0, 2))[bb]]])


@lru_cache(maxsize=512)
def end_factor(radius, u, v, t):
    """Match the charge of a twelve-cell wire at unit potential to the round wire.

    Unknowns are the charges on the axis including both neighbours beyond
    the tips, then one row for each transverse direction. Opposite rows
    are mirror images. Only the first and last charge in each row see
    the end conductance. The reference has eight panels per axial cell.
    """
    from scipy.optimize import brentq

    target = _round_capacitance(_LENGTH*t, radius)
    potential = _potential(u, v, t)
    counts = (_AXIS, _SIDE, _SIDE)
    starts = np.cumsum((0, *counts))
    ends = np.r_[starts[:-1], starts[1:]-1]
    wire = slice(1, _AXIS-1)
    conductance = np.repeat([u*v/t, v*t/u, u*t/v], counts)
    factors = np.repeat([1., radial_factor(radius, u, v, u, v),
                         radial_factor(radius, u, v, v, u)], counts)

    def residual(factor):
        factors[ends] = factor
        change = conductance * (1 - 1 / factors)
        matrix = np.eye(len(factors)) - change[:, None] * potential
        rhs = -change
        matrix[wire] = potential[wire]
        rhs[wire] = 1
        charge = np.linalg.solve(matrix, rhs)
        return charge[:_AXIS].sum() + 2 * charge[_AXIS:].sum() - target

    return brentq(residual, 1e-5, 1e4)
