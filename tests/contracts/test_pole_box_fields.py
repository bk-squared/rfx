"""Compare every field sample with the whole-grid ADE recurrence."""
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.boundaries.pec import apply_pec
from rfx.core.yee import init_materials, init_state, curl_h
from rfx.materials.debye import DebyePole, init_debye
from rfx.materials.lorentz import drude_pole, init_lorentz, lorentz_pole
from rfx.stepping.uniform_setup import _update_e_with_optional_dispersion
from rfx.stepping.yee import update_h


@pytest.mark.parametrize('case', ('half', 'edge', 'two'))
def test_pec_fields_against_whole_grid(case):
    shape = (13, 11, 9)
    dt, dx = 1e-12, .001
    wall = (True,) * 3
    mat = init_materials(shape)
    mask = np.zeros(shape, bool)
    if case == 'half':
        mask[:6] = True
        coeff, initial = init_debye([DebyePole(2., 20e-12)], mat, dt, mask, high_wall=wall)
    else:
        if case == 'edge':
            mask[:6, 2:8, 3:6] = True
            poles = [drude_pole(2e10, 1e9)]
        else:
            mask[3:9, 2:8, 3:6] = True
            poles = [lorentz_pole(2., 2e10, 1e9), lorentz_pole(.5, 4e10, 2e9)]
        coeff, initial = init_lorentz(poles, mat, dt, mask, high_wall=wall)
    assert np.prod(initial.box.shape) < np.prod(shape)

    def reference(st, aux):
        curls = curl_h(st.hx, st.hy, st.hz, dx, (False,) * 3, scale_after=True)
        fields, updates = {}, {}
        for c, a in enumerate('xyz'):
            e = getattr(st, 'e' + a)
            p = getattr(aux, 'p' + a)
            base = coeff.ca[c] * e + coeff.cb[c] * curls[c]
            if case == 'half':
                new = base + jnp.sum(coeff.cc[c] * p, axis=0)
                updates['p' + a] = coeff.alpha * p + coeff.beta[c] * (new[None] + e[None])
            else:
                v = getattr(aux, 'v' + a)
                dv = (v + (coeff.c[c] * e[None] - coeff.damping * v)) - coeff.restoring * p
                updates['v' + a] = dv
                updates['p' + a] = p + dv
                new = base - coeff.cc[c] * jnp.sum(dv, axis=0)
            fields['e' + a] = new
        return st._replace(**fields, step=st.step + 1), aux._replace(**updates)

    def record(whole):
        def step(carry, _):
            st, aux = carry
            st = update_h(st, mat, dt, dx, high_wall=wall)
            if whole:
                st, aux = reference(st, aux)
            else:
                key = 'debye' if case == 'half' else 'lorentz'
                st, d, l = _update_e_with_optional_dispersion(
                    st, mat, dt, dx, high_wall=wall, **{key: (coeff, aux)})
                aux = d if case == 'half' else l
            st = apply_pec(st)
            return (st, aux), jnp.stack(st[:6])

        st = init_state(shape)
        st = st._replace(ez=st.ez.at[5, 5, 4].set(1.))
        aux = initial
        if whole:
            aux = jax.tree.map(lambda a: jnp.zeros((a.shape[0],) + shape, a.dtype), aux)._replace(box=None)
        return np.asarray(jax.lax.scan(step, (st, aux), None, length=32)[1])

    want, got = record(True), record(False)
    for group in (slice(0, 3), slice(3, 6)):
        peaks = np.abs(want[:, group]).max(axis=(1, 2, 3, 4))
        errors = np.abs(got[:, group] - want[:, group]).max(axis=(1, 2, 3, 4))
        bound = 1.2e-7 * np.cumsum(peaks, dtype=np.float64)
        assert np.all(peaks > 0)
        print(case, group, [np.max(errors[:n] / bound[:n]) for n in (8, 16, 32)], file=sys.stderr)
        assert np.all(errors <= bound)
