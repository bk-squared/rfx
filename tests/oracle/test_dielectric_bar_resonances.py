"""Resonances of a metal box with a dielectric bar, solved with rfx's smoothed permittivity on the Yee lattice.

The reference is a spectral-element solution of the same two scalar problems, with
element faces on the bar's faces. It shares no code and no mesh with rfx. The faces
of the bar cut the cells. With the filled part of each cell at the bar's four edges
the five lowest modes are within the bars below. With the fill of one face alone the
rms error of the TE modes is 0.62 % on 20 cells, where this rule gives 0.26 %.
"""
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from rfx import Box, Simulation
from rfx.geometry.smoothing import compute_smoothed_eps

SIDE = 1e-2
BAR_X, BAR_Y, EPS = (.3137, .6841), (.2713, .5927), 10.
MODES = 5


def _line(faces, degree):
    """1-D mass and stiffness over [0, 1], whole and over the bar alone."""
    legendre = np.polynomial.legendre
    nodes = np.r_[-1., np.sort(legendre.Legendre.basis(degree).deriv().roots().real), 1.]
    x, w = legendre.leggauss(degree + 2)
    vander = np.linalg.inv(legendre.legvander(nodes, degree))
    value = legendre.legvander(x, degree) @ vander
    slope = np.stack([legendre.legval(x, legendre.legder(np.eye(degree + 1)[k]))
                      for k in range(degree + 1)], axis=1) @ vander
    size = 3 * degree + 1
    mass, stiff, mass_bar, stiff_bar = np.zeros((4, size, size))
    for element, (lo, hi) in enumerate(zip((0., *faces), (*faces, 1.))):
        part = slice(element * degree, (element + 1) * degree + 1)
        m, k = value.T * w @ value * (hi - lo) / 2, slope.T * w @ slope * 2 / (hi - lo)
        mass[part, part] += m
        stiff[part, part] += k
        if element == 1:
            mass_bar[part, part] += m
            stiff_bar[part, part] += k
    return mass, stiff, mass_bar, stiff_bar


def _reference(degree):
    (mx, kx, mxb, kxb), (my, ky, myb, kyb) = _line(BAR_X, degree), _line(BAR_Y, degree)
    inside = np.ix_(*[np.ravel(np.pad(np.ones((len(mx) - 2, len(my) - 2), bool), 1)).nonzero()[0]] * 2)
    curl = np.kron(kx, my) + np.kron(mx, ky)
    tm = la.eigh(curl[inside], (np.kron(mx, my) + (EPS - 1) * np.kron(mxb, myb))[inside],
                 eigvals_only=True, subset_by_index=(0, MODES - 1))
    te = la.eigh(curl + (1 / EPS - 1) * (np.kron(kxb, myb) + np.kron(mxb, kyb)), np.kron(mx, my),
                 eigvals_only=True, subset_by_index=(1, MODES))
    return np.sqrt(tm), np.sqrt(te)


def _yee(n):
    h = SIDE / n
    grid = Simulation(freq_max=5e9, domain=(SIDE, SIDE, 2 * h), dx=h, boundary='pec', cpml_layers=0).freeze_mesh()
    bar = Box((BAR_X[0] * SIDE, BAR_Y[0] * SIDE, -SIDE), (BAR_X[1] * SIDE, BAR_Y[1] * SIDE, SIDE))
    ex, ey, ez = (np.asarray(value, dtype=float)[:, :, 1]
                  for value in compute_smoothed_eps(grid, [(bar, EPS)], dtype=jnp.float32))
    step = sp.diags([-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1)).tocsc()[:, 1:n] * n
    second, walls, cells = step.T @ step, sp.identity(n - 1), sp.identity(n)
    tm = sla.eigsh((sp.kron(second, walls) + sp.kron(walls, second)).tocsc(), MODES,
                   M=sp.diags(ez[1:n, 1:n].ravel()).tocsc(), sigma=0, return_eigenvectors=False)
    along_x, along_y = sp.kron(step.T, cells), sp.kron(cells, step.T)
    te = sla.eigsh((along_x.T @ sp.diags(1 / ey[1:n, :n].ravel()) @ along_x
                    + along_y.T @ sp.diags(1 / ex[:n, 1:n].ravel()) @ along_y).tocsc(),
                   MODES + 1, sigma=-1., return_eigenvectors=False)
    return np.sqrt(np.sort(tm)), np.sqrt(np.sort(te)[1:])


def test_dielectric_bar_resonances():
    reference, coarser = _reference(12), _reference(9)
    for a, b in zip(reference, coarser):
        np.testing.assert_allclose(b, a, rtol=2e-4)
    error = np.array([[np.sqrt(np.mean((found / exact - 1) ** 2)) for found, exact in zip(_yee(n), reference)]
                      for n in (10, 20, 40)])
    print('rms error of five modes, TM and TE, on 10, 20 and 40 cells:', error.round(5).tolist())
    assert np.all(error <= [[.040, .019], [.0125, .0035], [.0034, .0013]]), error
