"""Mixed precision must take the field differences of the absorber in float32."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Simulation
from rfx.boundaries.cpml import CPMLParams, apply_cpml_e, apply_cpml_h, init_cpml
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import init_state
from rfx.grid import Grid


def one_face(axis, side, magnetic, weight, kappa, framed=False):
    g = Grid(freq_max=12e9, domain=(.008,)*3, dx=.001, cpml_layers=4)
    state = init_state(g.shape, field_dtype=jnp.float16)
    _, psi = init_cpml(g, field_dtype=jnp.float16)
    u = jnp.ones(g.cpml_layers, dtype=jnp.float32)
    params = CPMLParams(sigma=0*u, kappa=kappa*u, alpha=0*u, b=u, c=weight*u)
    normal = "xyz"[axis]
    face = normal + "_" + side
    e, h = "e" + "xyz"[(axis+1) % 3], "h" + "xyz"[(axis+2) % 3]
    source, dest, step = (e, h, apply_cpml_h) if magnetic else (h, e, apply_cpml_e)
    lo, hi = (1, g.shape[axis]-2) if framed else (0, g.shape[axis])
    frame = {normal: (lo, hi)} if framed else None
    at = [n//2 for n in g.shape]
    at[axis] = lo+1 if side == "lo" else hi-3
    node = tuple(at)
    at[axis] += int(magnetic)
    edge = tuple(at)
    at[axis] = 1 if side == "lo" else g.cpml_layers-3
    psi_node = tuple(at)

    def apply(amplitude):
        field = getattr(state, source).at[edge].set(amplitude)
        updated, memory = step(state._replace(**{source: field}), params, psi, g,
                               axes=normal, faces=(face,), frame=frame)
        assert getattr(updated, source).dtype == jnp.float16
        assert getattr(updated, dest).dtype == jnp.float16
        return getattr(updated, dest), getattr(memory, "psi_" + dest + "_" + normal + side)

    return apply, node, psi_node, float(g.dt)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", ["lo", "hi"])
@pytest.mark.parametrize("magnetic", [False, True])
def test_zero_weight_does_not_poison_field_or_memory(axis, side, magnetic):
    apply, _, _, _ = one_face(axis, side, magnetic, 0., 1.)
    jump = jnp.float16(69.75)
    primal, tangent = jax.jvp(apply, (jump,), (jump,))
    for field, memory in (primal, tangent):
        np.testing.assert_array_equal(field, 0.)
        np.testing.assert_array_equal(memory, 0.)


@pytest.mark.parametrize("magnetic", [True, False])
@pytest.mark.parametrize("side,kappa", [("lo", 1.), ("hi", 2.)])
def test_nonzero_face_slope_and_transpose(magnetic, side, kappa):
    c, seed = -.125, jnp.float16(.0625)
    apply, node, psi_node, dt = one_face(0, side, magnetic, c, kappa, framed=side == "hi")
    unit = jnp.float16(1.)
    (value, memory), (push, pushed_memory) = jax.jvp(apply, (unit,), (unit,))
    _, pull = jax.vjp(lambda x: apply(x)[0][node], unit)
    medium = 1.25663706212e-6 if magnetic else 8.8541878128e-12
    slope = -dt * (c + 1/kappa - 1) / (medium * .001)
    for m in (memory, pushed_memory):
        assert m.dtype == jnp.float32
        np.testing.assert_allclose(m[psi_node], c/.001, rtol=2e-7)
    for measured, reference in ((value[node], slope), (push[node], slope),
                                (pull(seed)[0], slope*float(seed))):
        rounded = np.float16(reference)
        assert rounded > 0
        assert float(measured) == pytest.approx(float(rounded), rel=0, abs=float(np.spacing(rounded)))


@pytest.mark.parametrize("peak", [1., 400., 1000.])
def test_strong_wave_leaves_an_open_model_in_mixed_precision(peak):
    h = .001

    def pulse(time):
        carrier = jnp.sin(2*jnp.pi*10e9*time)*jnp.exp(-((time-250e-12)/70e-12)**2)
        return 2*peak*h*h/376.730313668*carrier

    records = []
    for precision in ("float32", "mixed"):
        sim = Simulation(freq_max=15e9, domain=(.06, h, h), dx=h, cpml_layers=16,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"), precision=precision)
        sim.add_source((.03, 0., 0.), "ey", amplitude_kind="current", waveform=CustomWaveform(pulse))
        for x in (.01, .05):
            sim.add_probe((x, 0., 0.), "ey")
        records.append(np.asarray(sim.run(n_steps=1000, compute_s_params=False).time_series, np.float64))
    single, mixed = records
    assert np.max(abs(single)) > .8*peak
    np.testing.assert_allclose(mixed, single, rtol=0, atol=.01*np.max(abs(single)))


def test_forward_derivative_in_mixed_precision_matches_single():
    h, slopes = .0005, []

    def pulse(time):
        u = time/45e-12 - 8.
        return (400*h*h/376.730313668)*u*jnp.exp(-u*u/2)

    for precision in ("float32", "mixed"):
        sim = Simulation(freq_max=12e9, domain=(.04, h, h), dx=h, cpml_layers=40, precision=precision,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
        sim.add_source((.02, 0., 0.), "ey", amplitude_kind="current", waveform=CustomWaveform(pulse))
        sim.add_probe((.028, 0., 0.), "ey")
        grid = sim._build_grid()
        x = jnp.arange(grid.shape[0])[:, None, None]
        inside = (x >= grid.index_of("x", .004)) & (x < grid.index_of("x", .036))

        def loss(q):
            eps = jnp.where(inside, 1.2*(1+q), 1.)
            mu = jnp.where(inside, 1.2*(1+1.3*q), 1.)
            result = sim.forward(n_steps=1000, eps_override=eps, mu_r_override=mu, checkpoint=True, skip_preflight=True)
            z = result.time_series[:, 0].astype(jnp.float32)/200
            return (z @ z)*result.dt/(45e-12*jnp.sqrt(jnp.pi)/2)

        slopes.append(float(jax.jit(lambda q: jax.jvp(loss, (q,), (jnp.ones_like(q),)))(0.)[1]))
    assert slopes[0] == pytest.approx(.364, abs=.001)
    assert slopes[1] == pytest.approx(slopes[0], rel=.01)
