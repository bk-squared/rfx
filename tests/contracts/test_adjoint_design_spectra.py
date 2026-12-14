"""The reciprocity overlap must retain small late contributions on every edge."""

import jax
import jax.numpy as jnp
import numpy as np

from rfx.stepping.adjoint_scan import _add_design_terms


def test_small_late_terms_survive_in_each_design_spectrum():
    scale = np.array([[1+2j, -2+1j], [4-1j, -1-4j], [-2-4j, 4-2j]], np.complex64)
    terms = np.broadcast_to(scale, (4097, 3, 2)).copy()
    terms[1:] *= 2**-25

    def accumulate(data):
        zeros = tuple((jnp.zeros_like(x), jnp.zeros_like(x)) for x in data[0])

        def step(pairs, row):
            return _add_design_terms(pairs, row), None

        result, _ = jax.lax.scan(step, zeros, data)
        return jnp.stack([total for total, _ in result])

    actual = jax.jit(accumulate)(terms)
    reference = terms.sum(axis=0, dtype=np.complex128)
    np.testing.assert_allclose(actual, reference, rtol=2**-22, atol=0)
