"""A derivative in chi3 takes the passes of the plain run, and the looped passes are the written-out ones."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import init_state
from rfx.stepping import kerr
from tests._x64_compat import enable_x64

SHAPE = (7, 6, 5)
GEOMETRY = dict(periodic=(False,) * 3, high_wall=(False,) * 3, shape=SHAPE)


def _signs(run):
    seen = []

    def loss(chi3):
        cells = jnp.full(SHAPE, 1.0) * chi3
        marked = kerr.falling_edges(cells, grid=None, periodic=(False,) * 3)
        seen.append(marked)
        return jnp.sum(cells)

    run(loss)
    return seen[-1]


@pytest.mark.parametrize("run", [
    lambda f, x: jax.grad(f)(x), lambda f, x: jax.jvp(f, (x,), (x,)),
    lambda f, x: jax.grad(jax.grad(f))(x)], ids=["grad", "jvp", "second"])
def test_the_sign_of_a_differentiated_chi3_is_read(run, monkeypatch):
    monkeypatch.setattr(kerr, "edge_chi3", lambda cells, **_: (cells,) * 3)
    assert _signs(lambda f: run(f, 1.0)) is None
    assert all(bool(np.all(part)) for part in _signs(lambda f: run(f, -1.0)))


def _written_out(state, stored, chi3, strength, falling):
    """The falling passes one after another, each third one taken to the limit of its series."""
    total = tuple(e + s for e, s in zip((state.ex, state.ey, state.ez), stored))
    own = kerr._own_shares(total, chi3, strength, **GEOMETRY)
    index = tuple(jnp.where(v < 0, kerr._own_cubic(v, a, 0.0), kerr._index_strength(jnp.where(v < 0, 0.0, v)))
                  for v, a in zip(kerr.edge_index(total, chi3, strength, **GEOMETRY), own))

    def once(index):
        share = kerr.edge_index(tuple(y / (1.0 + u) for y, u in zip(total, index)), chi3, strength, **GEOMETRY)
        return tuple(kerr._own_cubic(v, a, u) for v, a, u in zip(share, own, index))

    terms = [index, once(index)]
    for left in reversed(range(9)):
        terms.append(tuple(jnp.where(f, n, o) for f, n, o in zip(falling, once(terms[-1]), terms[-1])))
        if len(terms) == 3 and left:
            terms = [tuple(jnp.where(f, kerr._series_limit(*t), t[2]) for f, t in zip(falling, zip(*terms)))]
    return tuple(y / (1.0 + u) for y, u in zip(total, terms[-1]))


def test_the_looped_passes_are_the_written_out_passes():
    with enable_x64():
        rng = np.random.default_rng(5)
        state = init_state(SHAPE)
        fields = [jnp.asarray(rng.uniform(-1, 1, SHAPE)) for _ in range(3)]
        state = state._replace(ex=fields[0], ey=fields[1], ez=fields[2])
        stored = tuple(jnp.zeros(SHAPE) for _ in range(3))
        strength = tuple(jnp.full(SHAPE, 0.4) for _ in range(3))
        cells = jnp.asarray(np.where(rng.uniform(size=SHAPE) < 0.5, -0.06, 0.2))
        falling = tuple(share < 0 for share in kerr._edge_shares(jnp.minimum(cells, 0.0), strength, **GEOMETRY))
        assert any(bool(np.any(f)) and not bool(np.all(f)) for f in falling)

        def looped(scale):
            out, _ = kerr.kerr_step(state, stored, cells * scale, strength, falling=falling, **GEOMETRY)
            return jnp.stack([out.ex, out.ey, out.ez])

        def reference(scale):
            return jnp.stack(_written_out(state, stored, cells * scale, strength, falling))

        one = (jnp.asarray(1.0),)
        for ours, theirs in zip(jax.jvp(looped, one, one), jax.jvp(reference, one, one)):
            assert np.all(np.isfinite(theirs)) and np.max(np.abs(theirs)) > 0
            np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12 * float(np.max(np.abs(theirs))))
        cotangent = jnp.asarray(rng.normal(size=(3, *SHAPE)))
        back = [jax.grad(lambda x, f=f: jnp.sum(cotangent * f(x)))(one[0]) for f in (looped, reference)]
        np.testing.assert_allclose(back[0], back[1], rtol=1e-11)
