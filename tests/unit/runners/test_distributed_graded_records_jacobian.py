"""Batched forward-mode tangents preserve the slab axis and physical records."""
import jax
import jax.numpy as jnp
import pytest
from rfx.observables import jacobian_fwd
from tests.unit.runners._graded_records_batching import CASES, check_shapes, compare, problem


@pytest.mark.parametrize(('boundary', 'kind'), CASES)
def test_batched_jacobian_records(kind, boundary, monkeypatch):
    """The parity bar allows the different programs compiled through jax.vmap/jvp."""
    solve = problem(kind, boundary, monkeypatch)
    alpha = jnp.float32(1.)
    primal, tangent = jax.jvp(lambda a: solve(a, False), (alpha,), (jnp.ones_like(alpha),))
    actual, jacobian = jacobian_fwd(lambda a: solve(a, True), alpha)
    jax.block_until_ready((actual, jacobian))
    check_shapes(kind, actual, primal)
    check_shapes(kind, jacobian, tangent, (1,))
    failures = []
    for name, observed, expected in (('primal', actual, primal),
            ('tangent', jax.tree.map(lambda a: a[0], jacobian), tangent)):
        try:
            compare(observed, expected, kind=kind, boundary=boundary, transform=f'jacobian/{name}')
        except AssertionError as error:
            failures.append(str(error))
    assert not failures, ('batching bar', failures)
