"""The window table grows with the overlap of the windows, not with their number."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.energy_windows import WindowSpec, _weights
from tests.contracts.test_energy_windows import FILM, cavity

N = 48
PARTITION = [(i, i + 1, np.array([.5 + i / N])) for i in range(1, 41)]
OVERLAP = [(1, 9, np.linspace(.2, 1., 8)), (6, N, np.linspace(1., .2, N - 6)), (0, 48, None), (12, 20, np.zeros(8))]


def _together_and_apart(windows, traced):
    def total(scale, apart):
        sim = cavity("uniform", 2.9e3)
        rows = [(a, b, jnp.ones(b - a) * scale if w is None else jnp.asarray(w) * scale) for a, b, w in windows] \
            if traced else windows
        for name, group in enumerate([[row] for row in rows] if apart else [rows]):
            sim.add_energy_windows(str(name), group, loss=(FILM,))
        found = sim.forward(n_steps=N, skip_preflight=True).energy_windows.values()
        return [jnp.concatenate([getattr(w, "stored") for w in found]), jnp.concatenate([w.loss[FILM] for w in found])]

    if not traced:
        return total(1., False), total(1., True)
    return tuple(jax.jacrev(lambda s: total(s, apart))(1.) for apart in (False, True))


@pytest.mark.parametrize("windows", [PARTITION, OVERLAP], ids=["partition", "overlap"])
@pytest.mark.parametrize("traced", [False, True], ids=["values", "gradient"])
@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_a_window_does_not_depend_on_the_others(windows, traced, x64):
    with jax.enable_x64(x64):
        together, apart = _together_and_apart(windows, traced)
        for one, other in zip(together, apart):
            assert np.any(np.asarray(other))
            peak = np.abs(np.asarray(other)).max()
            np.testing.assert_allclose(one, other, rtol=1e-12 if x64 else 0, atol=0 if x64 else 1e-6 * peak)


@pytest.mark.parametrize("windows, columns", [
    ([(i * 10, i * 10 + 10, None) for i in range(500)], 1),
    ([(i * 10, i * 10 + 15, None) for i in range(499)], 2),
    ([(0, 5000, None), (0, 10, None), (10, 20, None), (15, 30, None)], 3),
])
def test_the_table_is_as_wide_as_the_overlap(windows, columns):
    served, weights = _weights(WindowSpec("w", tuple(windows), ()), 5000)
    assert served.shape == weights.shape == (5000, columns)
    for i, (start, stop, _) in enumerate(windows):
        np.testing.assert_array_equal(np.flatnonzero((np.asarray(served) == i).any(1)), np.arange(start, stop))
