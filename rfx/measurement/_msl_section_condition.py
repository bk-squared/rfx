"""Sparse singular-value ratio of the equilibrated bordered section Jacobian."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, splu, svds

from rfx.errors import RfxUnsupported


def factor_border(matrix):
    """A singular bordered factorization differs from an unavailable one."""
    try:
        return splu(matrix.tocsc())
    except RuntimeError as exc:
        if 'exactly singular' in str(exc).lower():
            raise RfxUnsupported('msl_mode_derivative_singular: exactly singular bordered factorization') from exc
        raise RfxUnsupported('msl_section_condition_undecided: bordered factorization unavailable') from exc
    except (MemoryError, ValueError) as exc:
        raise RfxUnsupported('msl_section_condition_undecided: bordered factorization unavailable') from exc


def _equilibrate(border, eigenvalue):
    """Scale the eigenvalue column, then equilibrate rows and columns once."""
    matrix = sparse.csc_matrix(border, dtype=np.complex128)
    columns = np.ones(matrix.shape[1])
    columns[-1] = max(1, abs(eigenvalue))
    matrix = matrix @ sparse.diags(columns)
    for axis in (1, 0):
        scale = np.asarray(abs(matrix).max(axis=axis).toarray()).ravel()
        if not np.isfinite(scale).all():
            raise RfxUnsupported('msl_section_condition_undecided: nonfinite equilibration scale')
        if np.any(scale == 0):
            raise RfxUnsupported('msl_mode_derivative_singular: zero equilibration scale')
        inverse = sparse.diags(1 / scale)
        if axis == 1:
            rows = 1 / scale
            matrix = inverse @ matrix
        else:
            columns /= scale
            matrix = matrix @ inverse
    return matrix.tocsc(), rows, columns


def sparse_condition_ratio(border, eigenvalue, *, with_solve=False):
    """Estimate sigma_min/sigma_max of the once-equilibrated complex border."""
    try:
        matrix, rows, columns = _equilibrate(border, eigenvalue)
        factor = factor_border(sparse.csc_matrix(border, dtype=np.complex128))
        def apply(value, first, last, trans):
            shape = (-1,) + (1,) * (value.ndim - 1)
            return factor.solve(value / first.reshape(shape), trans=trans) / last.reshape(shape)
        inverse = LinearOperator(matrix.shape, dtype=np.complex128,
            matvec=lambda value: apply(value, rows, columns, 'N'), matmat=lambda value: apply(value, rows, columns, 'N'),
            rmatvec=lambda value: apply(value, columns, rows, 'H'), rmatmat=lambda value: apply(value, columns, rows, 'H'))
        largest = svds(matrix, k=1, which='LM', return_singular_vectors=False)[0]
        largest_inverse = svds(inverse, k=1, which='LM', return_singular_vectors=False)[0]
        if not np.isfinite([largest, largest_inverse]).all() or largest <= 0 or largest_inverse <= 0:
            raise RfxUnsupported('msl_section_condition_undecided: nonfinite singular-value estimate')
        ratio = (1 / largest_inverse) / largest
        if not np.isfinite(ratio):
            raise RfxUnsupported('msl_section_condition_undecided: nonfinite singular-value ratio')
        if with_solve:
            return float(ratio), factor
        return float(ratio)
    except RfxUnsupported:
        raise
    except (ArpackNoConvergence, MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        raise RfxUnsupported('msl_section_condition_undecided: sparse singular-value estimate unavailable') from exc
