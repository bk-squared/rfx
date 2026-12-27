"""The paired waveguide source rounds each aperture sum once, to the field's own precision."""
import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core import yee
from rfx.stepping.waveguide_source import apply_waveguide_port_e, apply_waveguide_port_h

DX, DT, SHAPE = 1e-3, np.float64(1.8e-12), (7, 5, 8)
PLANE = {("H", "+x"): 2, ("H", "-x"): 3, ("E", "+x"): 3, ("E", "-x"): 3}


def fields_before(dtype):
    k = np.arange(np.prod(SHAPE)).reshape(SHAPE)
    return yee.FDTDState(*(jnp.asarray((-1.) ** (c + k) * (1 + ((k + 3 * c) % 31) / 32), dtype) for c in range(6)),
                         jnp.int32(1))


def port(amplitude, direction):
    p = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4) / 16
    return SimpleNamespace(
        x_index=3, normal_axis="x", direction=direction, u_lo=1, u_hi=4, v_lo=2, v_hi=6, src_amp=amplitude,
        medium=SimpleNamespace(mu_r=1., eps_r=1.), h_u_component="hy", h_v_component="hz", e_u_component="ey",
        e_v_component="ez", ey_profile=p, ez_profile=-2 * p, hy_profile=p / 256, hz_profile=-p / 128,
        e_inc_table=jnp.array([0, .75, 0], jnp.float32), h_inc_table=jnp.array([0, -1 / 512, 0], jnp.float32))


def scattered(state, cfg, kind):
    """The same sums by JAX's own indexed addition, which rounds the sum to the field's precision and warns."""
    if kind == "H":
        mu = yee.component_h_materials(yee.MaterialArrays(None, None, 1.), high_wall=(False,) * 3)[0]
        scale, value = DT / (mu * yee.MU_0 * DX), cfg.src_amp * cfg.e_inc_table[1]
        sign = -1. if cfg.direction == "+x" else 1.
        add = dict(hy=sign * scale * value * cfg.ez_profile, hz=-sign * scale * value * cfg.ey_profile)
    else:
        scale, value = DT / (yee.EPS_0 * 1. * DX), cfg.src_amp * cfg.h_inc_table[1]
        add = dict(ey=scale * value * cfg.hz_profile, ez=-scale * value * cfg.hy_profile)
    at = PLANE[kind, cfg.direction], slice(1, 4), slice(2, 6)
    return state._replace(**{name: getattr(state, name).at[at].add(more) for name, more in add.items()})


@pytest.mark.parametrize("kind", ["H", "E"])
@pytest.mark.parametrize("direction", ["+x", "-x"])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("x64", [False, True])
def test_the_paired_source_rounds_each_sum_once(x64, dtype, direction, kind):
    source = apply_waveguide_port_h if kind == "H" else apply_waveguide_port_e
    with jax.enable_x64(x64):
        state = fields_before(dtype)

        def run(add):
            step = jax.jit(lambda amplitude: add(port(amplitude, direction))[:6])
            return jax.tree.map(np.asarray, jax.jvp(step, (1.25,), (1.,)))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = run(lambda cfg: scattered(state, cfg, kind))
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            got = run(lambda cfg: source(state, cfg, 1, DT, DX))
    assert not [str(w.message) for w in raised if "scatter" in str(w.message)]
    for name, want, have in zip(("field", "derivative"), expected, got):
        for component, a, b in zip(yee.FDTDState._fields, want, have):
            assert b.dtype == np.dtype(dtype)
            assert a.tobytes() == b.tobytes(), (name, component)
    driven = [yee.FDTDState._fields.index(kind.lower() + axis) for axis in "yz"]
    assert all(np.count_nonzero(got[1][n]) == 12 for n in driven)
