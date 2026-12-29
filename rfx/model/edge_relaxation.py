"""Passive partial fractions in s dt or (s² + 2 delta s) dt²."""

import numpy as np


def shifted_poles(rates, strengths, curvature):
    """Diagonalize the rank-one update for chi/(1+c chi) once per distinct c."""
    c, index = np.unique(np.asarray(curvature, np.float64), return_inverse=True)
    g = np.asarray(rates, np.float64)
    u = np.sqrt(np.asarray(strengths, np.float64))
    q, v = np.linalg.eigh(np.diag(g) + c[:, None, None] * np.outer(u, u))
    residues = (u @ v)**2
    return [(np.maximum(0., rate[index]).reshape(np.shape(curvature)), a[index].reshape(np.shape(curvature)))
            for rate, a in zip(q.T, residues.T)]
