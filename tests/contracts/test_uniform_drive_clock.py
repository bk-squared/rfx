"""The prescribed current, not just the result labels, follows the field clock."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.sources.sources import CWSource


_EPS = 8.8541878128e-12
_C = 299792458.


@pytest.mark.parametrize("order,rows,onset", [(2, 132, 121), (4, 154, 141)])
def test_delayed_field_turns_on_in_the_requested_periods(order, rows, onset):
    sim = rfx.Simulation(domain=(.024,) * 3, dx=.002, boundary="pec",
                         freq_max=8e9, stencil_order=order)
    point = (.012,) * 3
    pulse = rfx.CustomWaveform(lambda t: jnp.where((t >= 460e-12) & (t < 470e-12), 1., 0.))
    sim.add_source(point, "ez", amplitude_kind="field", waveform=pulse)
    sim.add_probe(point, "ez")
    traces = []
    for solve in (sim.run, sim.forward):
        for kwargs in (dict(num_periods=4), dict(n_steps=rows)):
            out = solve(**kwargs)
            assert (rows - 1) * out.dt < 4 / 8e9 <= rows * out.dt
            trace = np.asarray(out.time_series[:, 0])
            assert trace.shape == (rows,)
            np.testing.assert_array_equal(trace[:onset], 0.)
            assert trace[onset] == 1.
            traces.append(trace)
    for trace in traces[1:]:
        np.testing.assert_array_equal(trace, traces[0])


def test_fourth_order_sequential_sweep_uses_the_same_duration():
    sim = rfx.Simulation(domain=(.024,) * 3, dx=.002, boundary="pec",
                         freq_max=8e9, stencil_order=4)
    sim.add_material("block", eps_r=2.)
    sim.add(rfx.Box((.004,) * 3, (.020,) * 3), material="block")
    point = (.012,) * 3
    pulse = rfx.CustomWaveform(lambda t: jnp.where(t >= 460e-12, 1., 0.))
    sim.add_source(point, "ez", amplitude_kind="field", waveform=pulse)
    sim.add_probe(point, "ez")
    sim.add_flux_monitor(axis="x", coordinate=.018, freqs=jnp.array([1e9]))
    with pytest.warns(UserWarning, match="Falling back to sequential"):
        batch = rfx.vmap_material_sweep(sim, "block.eps_r", [2., 3.], num_periods=4)
    assert batch.time_series.shape == (2, 154, 1)
    np.testing.assert_array_equal(batch.time_series[:, :141], 0.)
    np.testing.assert_array_equal(batch.time_series[:, 141], 1.)


def _periodic(h, order, extent=(.012,) * 3):
    return rfx.Simulation(domain=extent, dx=h, boundary=dict.fromkeys("xyz", "periodic"),
                          freq_max=9e9, stencil_order=order)


@pytest.mark.parametrize("order,a", [(2, 1.), (4, .857)])
def test_current_uses_loaded_edge_coefficient(order, a):
    h = .002
    nominal = .99 * h / (_C * np.sqrt(3))
    sim = _periodic(h, order)
    sim.add_material("loss", eps_r=1., sigma=2 * _EPS / nominal)
    sim.add(rfx.Box((0.,) * 3, (.012,) * 3), material="loss")
    point = (.006,) * 3
    sim.add_source(point, "ez", amplitude_kind="current",
                   waveform=rfx.CustomWaveform(lambda t: jnp.where(t == 0., 1e-9, 0.)))
    sim.add_probe(point, "ez")
    scale = _EPS * h**3 / (nominal * 1e-9)
    snap = rfx.SnapshotSpec(interval=1, components=("ez",))
    result = sim.run(n_steps=2, snapshot=snap)
    sums = np.asarray(result.snapshots["ez"]).sum(axis=(1, 2, 3), dtype=np.float64) * scale
    first = a / (1 + a)
    np.testing.assert_allclose(sums, [first, first * (1 - a) / (1 + a)],
                               atol=9 * np.spacing(np.float32(first)), rtol=0)

    def start(r):
        out = sim.forward(n_steps=2, eps_override=jnp.full((6,) * 3, r))
        return out.time_series[0, 0] * scale

    np.testing.assert_allclose(jax.value_and_grad(start)(1.), [first, -a / (1 + a)**2],
                               atol=9 * np.spacing(np.float32(first)), rtol=0)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_periodic_curl_sum_recovers_current(m):
    from scipy.optimize import minimize_scalar

    h = .002 / m
    sim = _periodic(h, 4)
    sim.add_source((.006,) * 3, "ez", amplitude_kind="current",
                   waveform=CWSource(f0=6e9, amplitude=1e-9, ramp_steps=0))
    snap = rfx.SnapshotSpec(interval=1, components=("ez",))
    out = sim.run(n_steps=320 * m, snapshot=snap)
    total = np.asarray(out.snapshots["ez"]).sum(axis=(1, 2, 3), dtype=np.float64)
    current = np.diff(total, prepend=0.) * (_EPS * h**3 / out.dt / 1e-9)
    phase = 2 * np.pi * 1e9 * out.dt * np.arange(current.size)

    def fit(ghz):
        basis = np.column_stack((np.sin(phase * ghz), np.cos(phase * ghz)))
        coeff = np.linalg.lstsq(basis, current, rcond=None)[0]
        return np.linalg.norm(basis @ coeff - current), np.linalg.norm(coeff)

    freq = minimize_scalar(lambda f: fit(f)[0], bounds=(5.93, 6.07), method="bounded",
                           options={"xatol": 1e-10}).x
    assert freq == pytest.approx(6., rel=1e-5)
    assert fit(freq)[1] == pytest.approx(1., rel=1e-5)
    np.testing.assert_allclose(current, np.sin(6 * phase), atol=1e-4, rtol=0)


def _periodic_response(m, eps):
    """Fourier projection onto longitudinal and transverse electric fields.

    For a transverse mode the impulse response is cos((n+1/2)θ)/cos(θ/2).
    The longitudinal part is constant. The receiver is half a period in x
    from the drive, so successive x harmonics alternate sign.
    """
    h = .002 / m
    dt = .857 * .99 * h / (_C * np.sqrt(3))
    shape = (16 * m, 6 * m, 6 * m)
    modes = np.indices(shape, sparse=True)
    k2 = []
    for indices, size in zip(modes, shape):
        s = 2 * np.sin(np.pi * indices / size)
        k2.append((s + s**3 / 24)**2)
    norm = sum(k2)
    longitudinal = k2[2] / np.where(norm == 0., 1., norm)
    theta = 2 * np.arcsin(.5 * _C * dt / h * np.sqrt(norm / eps))
    parity = (-1.) ** modes[0]
    weight = parity * (1 - longitudinal) / np.cos(theta / 2)
    static = np.mean(parity * longitudinal)
    n = np.arange(320 * m)
    impulse = np.array([static + np.mean(weight * np.cos((i + .5) * theta)) for i in n])
    cycles = 6e9 * dt * n
    source = 1e-9 * np.sin(2 * np.pi * cycles) * np.sin(np.minimum(cycles, 2) * np.pi / 4)**2
    return np.convolve(impulse, source)[:len(n)] * dt / (_EPS * eps * h**3)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_ramped_current_design_gradient(m):
    sim = _periodic(.002 / m, 4, (.032, .012, .012))
    sim.add_source((.008, .006, .006), "ez", amplitude_kind="current",
                   waveform=CWSource(f0=6e9, amplitude=1e-9, ramp_steps=2))
    sim.add_probe((.024, .006, .006), "ez")

    def reference_power(eps):
        return np.mean((1000 * _periodic_response(m, eps))**2)

    delta = 1e-4
    slope = (reference_power(2.1 + delta) - reference_power(2.1 - delta)) / (2 * delta)
    expected = _periodic_response(m, 2.1)

    def power(eps, segments):
        result = sim.forward(n_steps=320 * m, eps_override=jnp.full((16 * m, 6 * m, 6 * m), eps),
                             checkpoint=segments is not None, checkpoint_segments=segments)
        field = result.time_series[:, 0]
        return jnp.mean((1000 * field)**2), field

    for segments in (None, 20):
        (_, field), gradient = jax.value_and_grad(power, has_aux=True)(2.1, segments)
        np.testing.assert_allclose(field, expected, atol=1e-4 * np.max(np.abs(expected)), rtol=0)
        assert float(gradient) == pytest.approx(slope, rel=1e-4)
