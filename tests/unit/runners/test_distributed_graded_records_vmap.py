"""A batch axis must not take the slab sharding of graded records."""
import jax
import jax.numpy as jnp
import pytest
from tests.unit.runners._graded_records_batching import CASES, check_shapes, compare, problem


@pytest.mark.parametrize(('boundary', 'kind'), CASES)
@pytest.mark.parametrize('batch', [1, 3])
def test_vmap_records(kind, boundary, batch, monkeypatch):
    solve = problem(kind, boundary, monkeypatch)
    alphas = jnp.linspace(.9, 1.1, batch)
    expected = [solve(a, False) for a in alphas]
    actual = jax.vmap(lambda a: solve(a, True))(alphas)
    jax.block_until_ready(actual)
    for reference in expected:
        check_shapes(kind, actual, reference, (batch,))
    failures = []
    for i, reference in enumerate(expected):
        try:
            compare(jax.tree.map(lambda a: a[i], actual), reference, kind=kind,
                    boundary=boundary, transform=f'vmap{batch}/element{i}')
        except AssertionError as error:
            failures.append(str(error))
    assert not failures, ('batching bar', failures)
