"""Sparse bordered conditioning agrees with a dense test-only referee."""

import jax
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence

from rfx.errors import RfxUnsupported
from rfx.measurement import _msl_section_condition as condition
from rfx.measurement._msl_section_solve import _Operator
from tests.unit.sparams._section_fixture import referee_section


def _dense_ratio(border, eigenvalue):
    matrix = border.toarray()
    matrix[:, -1] *= max(1, abs(eigenvalue))
    matrix /= np.max(abs(matrix), axis=1, keepdims=True)
    matrix /= np.max(abs(matrix), axis=0, keepdims=True)
    values = np.linalg.svd(matrix, compute_uv=False)
    return values[-1] / values[0]


def test_sparse_condition_matches_dense_referee_section():
    with jax.enable_x64():
        section = referee_section()
        values = np.stack((section.eps, section.sigma, section.mu, *section.ratios)).astype(float)
        operator = _Operator(section, 2e9, values)
        operator.solve()
        expected = _dense_ratio(operator.border, operator.k**2 * section.ds**2)
        assert abs(operator.condition - expected) / expected < 1e-8
        assert (operator.condition <= 1e-10) == (expected <= 1e-10)


@pytest.mark.parametrize('small,refused', [(2.**-30, False), (2.**-38, True)])
def test_sparse_condition_matches_dense_near_singular_border(small, refused):
    border = sparse.csc_matrix(np.array([[1, 1, 0, 0], [0, small, 1, 0],
                                        [0, small, -1, 0], [0, 0, 0, 1j]], complex))
    actual = condition.sparse_condition_ratio(border, 1.)
    expected = _dense_ratio(border, 1.)
    assert abs(actual - expected) / expected < 1e-8
    assert bool(actual <= 1e-10) == bool(expected <= 1e-10) == refused


def test_exactly_singular_condition_factorization_refused():
    border = sparse.csc_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], complex))
    with pytest.raises(RfxUnsupported, match='msl_mode_derivative_singular'):
        condition.sparse_condition_ratio(border, 1.)


@pytest.mark.parametrize('failure', ['arpack', 'memory', 'nonfinite'])
def test_sparse_condition_estimate_unavailable_refused(monkeypatch, failure):
    def unavailable(*args, **kwargs):
        if failure == 'arpack':
            raise ArpackNoConvergence('no converged estimate', np.empty(0), np.empty((3, 0)))
        if failure == 'memory':
            raise MemoryError('estimate unavailable')
        return np.array([np.nan])
    monkeypatch.setattr(condition, 'svds', unavailable)
    with pytest.raises(RfxUnsupported, match='msl_section_condition_undecided'):
        condition.sparse_condition_ratio(sparse.eye(3, dtype=complex, format='csc'), 1.)
