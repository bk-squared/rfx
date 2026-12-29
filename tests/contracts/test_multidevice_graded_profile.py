"""Qualification of a fixed-step, eight-parameter CPML wire resonator."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.record_end import source_end_step
from rfx.ringdown import gradient_witness
from rfx.sources._sampling import field_time_step
from tests._multi_device_scene import host_devices
from tests._x64_compat import enable_x64
from tests._multidevice_ringdown import (
    BINS, compare, evaluate, observable_tail, passing_tail, preserved_outputs, scene, size_record,
)
from tests.contracts.test_multidevice_graded_metrics import profile_arguments
from tests.contracts.test_multidevice_ringdown_completion import parity, report_parity, tail_parity

pytestmark = pytest.mark.distributed
POINTS = (0., .02e-3)


def fixture(p):
    return scene('graded', profile=profile_arguments(p))


@lru_cache(None)
def record():
    lengths = []
    for value in POINTS:
        sim, grid, spec, keys, seams = fixture(np.full(8, value))
        assert grid.shape == (37, 33, 27)
        assert seams == (13, 19, 26)
        n = size_record(sim, grid, spec)
        lengths.append(n)
        print('record', value, grid.shape, grid.dt, n, 'previous infeasible', n-1, keys, flush=True)
    assert lengths[0] == lengths[1]
    return lengths[0]


def gradient_record():
    """Half as long again as the record of S: the gradient's early window needs it to settle."""
    return record() * 3 // 2


def test_profile_record_size():
    assert (record(), gradient_record()) == (2128, 3192)


@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('delta,floor,reason', [
    (.6e-3, .88e-3, 'dt_min_cell=.*traced x'),
    (.8e-3, .1e-3, 'grading_ratio=.*exceeds'),
    (.4e-3, .5e-3, 'position .*traced x axis resolves to .*but to node'),
])
def test_profile_checks_before_stepping(entry, delta, floor, reason, monkeypatch):
    from rfx import Simulation
    from rfx.model.graded_admission import NominalProfile
    from rfx.runners import _distributed_nu_wrapped as wrapped

    def forbidden(*args, **kwargs):
        pytest.fail('an invalid profile reached the time loop')

    monkeypatch.setattr(wrapped, 'run_prepared', forbidden)
    nominal = np.full(8, .001)

    def read(p):
        widths = jnp.asarray(nominal).at[2].add(p).at[3].add(-p)
        sim = Simulation(domain=(.008, .008, .008), dx=.001, freq_max=10e9,
                         boundary='pec', dx_profile=widths, dt=1.e-13, dt_min_cell=floor,
                         nominal_profiles={'x': NominalProfile(nominal, (2, 4))})
        sim.add_source((.005, .004, .004), 'ez', amplitude_kind='current')
        x = .0026 if reason.startswith('position') else .006
        sim.add_probe((x, .004, .004), 'ez')
        if entry == 'run':
            return sim.run(n_steps=4, devices=host_devices(2), compute_s_params=False,
                           skip_preflight=True).time_series
        return sim.forward(n_steps=4, distributed=True, devices=host_devices(2),
                           checkpoint=False, skip_preflight=True).time_series

    with pytest.raises(ValueError, match=reason):
        jax.jvp(read, (jnp.float32(delta),), (jnp.float32(1),))


@pytest.mark.parametrize('derivative', [False, True])
@pytest.mark.parametrize('count', [2, 3])
def test_invalid_profile_inside_jit_raises_on_every_device(count, derivative):
    """A check raised on one device alone leaves the others waiting until the process is ended."""
    from rfx import Simulation
    from rfx.model.graded_admission import NominalProfile
    nominal = np.full(12, .001)

    def read(p):
        widths = jnp.asarray(nominal, jnp.float32).at[2].add(p).at[3].add(-p)
        sim = Simulation(domain=(.012, .008, .008), dx=.001, freq_max=10e9, boundary='pec', dx_profile=widths,
                         dt=1.e-13, dt_min_cell=.88e-3, nominal_profiles={'x': NominalProfile(nominal, (2, 4))})
        sim.add_source((.006, .004, .004), 'ez', amplitude_kind='current')
        sim.add_probe((.008, .004, .004), 'ez')
        return jnp.sum(sim.forward(n_steps=40, distributed=True, devices=host_devices(count), checkpoint=False,
                                   skip_preflight=True).time_series ** 2)

    call = jax.jit(jax.grad(read) if derivative else read)
    before = np.asarray(call(jnp.float32(.05e-3)))
    assert np.isfinite(before) and before != 0
    with pytest.raises(Exception, match='dt_min_cell=.*traced x'):
        jax.block_until_ready(call(jnp.float32(.6e-3)))
    np.testing.assert_array_equal(np.asarray(call(jnp.float32(.05e-3))), before)


@pytest.mark.parametrize('axis, at', [('x', .009), ('y', .006)])
@pytest.mark.parametrize('count', [2, 3])
def test_flux_gradient_on_a_traced_mesh(count, axis, at):
    """The cell areas and the normal weights follow the traced widths on each device."""
    from rfx import GaussianPulse, Simulation
    from rfx.core.jax_utils import is_tracer
    from rfx.model.graded_admission import NominalProfile
    from rfx.probes.probes import flux_spectrum

    def power(shift, devices):
        widths, nominal = {}, {}
        for name in 'xyz':
            cells = np.full(12 if name == 'x' else 8, .001)
            nominal[name] = NominalProfile(cells, (2, 7))
            widths[f'd{name}_profile'] = jnp.asarray(cells, shift.dtype).at[2].add(shift).at[6].add(-.5*shift)
        sim = Simulation(domain=(.012, .008, .008), dx=.001, freq_max=10e9, boundary='cpml', cpml_layers=4, dt=1.e-12,
                         dt_min_cell=.88e-3, nominal_profiles=nominal if is_tracer(shift) else None, **widths)
        sim.add_source((.006, .004, .004), 'ez', waveform=GaussianPulse(f0=7e9, bandwidth=.9), amplitude_kind='current')
        sim.add_flux_monitor(axis=axis, coordinate=at, freqs=np.array([5e9, 7e9, 9e9]), name='out')
        out = sim.forward(n_steps=160, distributed=devices is not None, devices=devices, checkpoint=False,
                          skip_preflight=True)
        return flux_spectrum(out.flux_monitors['out'])

    point = jnp.float32(.02e-3)
    scale = 1/float(np.max(np.abs(power(point, None))))
    one, several = (np.asarray([jax.grad(lambda v: power(v, devices)[k]*scale)(point) for k in (0, 1, 2)])
                    for devices in (None, host_devices(count)))
    assert np.isfinite(one).all() and np.abs(one).max() > 0
    np.testing.assert_allclose(several, one, rtol=0, atol=1e-4*np.abs(one).max())


@pytest.mark.parametrize('port', [False, True], ids=['source', 'port'])
@pytest.mark.parametrize('count', [2, 3])
def test_profile_gradient_outside_jit(count, port):
    """Eager reverse mode adds every reader's share of a cell width, wherever that reader ran."""
    from rfx import GaussianPulse, Simulation
    from rfx.model.graded_admission import NominalProfile

    def loss(shift, devices):
        widths, nominal = {}, {}
        for axis in 'xyz':
            cells = np.full(12 if axis == 'x' else 8, .001)
            nominal[axis] = NominalProfile(cells, (2, 4))
            widths[f'd{axis}_profile'] = jnp.asarray(cells, shift.dtype).at[2].add(shift).at[3].add(-shift)
        sim = Simulation(domain=(.012, .008, .008), dx=.001, freq_max=10e9, boundary='cpml', cpml_layers=4, dt=1.e-12,
                         dt_min_cell=.88e-3, nominal_profiles=nominal, **widths)
        pulse = GaussianPulse(f0=7e9, bandwidth=.9)
        if port:
            sim.add_port((.006, .004, .002), 'ez', impedance=50., extent=.002, waveform=pulse)
        else:
            sim.add_source((.006, .004, .004), 'ez', waveform=pulse, amplitude_kind='current')
        sim.add_probe((.008, .004, .004), 'ez')
        result = sim.forward(n_steps=120, distributed=devices is not None, devices=devices, checkpoint=False,
                             skip_preflight=True, port_s11_freqs=BINS if port else None)
        value = jnp.sum(result.time_series ** 2)
        return value + jnp.sum(jnp.abs(result.s_params) ** 2) if port else value

    one, several = (np.asarray(jax.grad(loss)(jnp.float32(.02e-3), devices))
                    for devices in (None, host_devices(count)))
    assert np.isfinite(one) and one != 0
    np.testing.assert_allclose(several, one, rtol=1e-4)


@pytest.mark.parametrize('count', [2, 3])
def test_a_jacobian_by_reverse_mode_on_a_graded_mesh(count):
    """The batch axis of the returning derivatives and an odd record both divide into no equal slabs."""
    from rfx import GaussianPulse, Simulation
    sim = Simulation(domain=(.0116, .006, .006), dx=.001, freq_max=10e9, boundary='pec',
                     dx_profile=np.r_[np.full(6, .001), np.full(7, .0008)])
    sim.add_source((.005, .003, .003), 'ez', waveform=GaussianPulse(f0=7e9, bandwidth=.9))
    for x in (.003, .009):
        sim.add_probe((x, .003, .003), 'ez')

    def read(eps, devices):
        a, b = sim.forward(n_steps=61, distributed=devices is not None, devices=devices, checkpoint=False,
                           skip_preflight=True, eps_override=eps).time_series.T
        return jnp.stack([a @ a, b @ b, a @ b, 2 * a @ a, a @ a + b @ b])

    eps = 2 * jnp.ones(sim._build_nonuniform_grid().shape, jnp.float32)
    one, several = (np.asarray(jax.jacrev(read)(eps, devices)) for devices in (None, host_devices(count)))
    peaks = np.abs(one).max(axis=(1, 2, 3), keepdims=True)
    assert np.all(peaks > 0)
    np.testing.assert_allclose(several / peaks, one / peaks, rtol=0, atol=1e-5)


@pytest.mark.parametrize('invalid', ['shape', 'process'])
def test_profile_requires_static_local_slabs(invalid):
    from types import SimpleNamespace
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.model.graded_admission import admit_distributed_grading

    sim = fixture(np.zeros(8))[0]
    devices = [*host_devices(2)]
    if invalid == 'process':
        devices[-1] = SimpleNamespace(process_index=jax.process_index() + 1)
    p = jnp.full((8, 1) if invalid == 'shape' else (8,), .001)

    def admit(x):
        admit_distributed_grading((x, None, None), sim=sim, devices=devices)
        return x

    reason = 'fixed cell and padding counts' if invalid == 'shape' else 'one JAX process'
    with pytest.raises(TracedStructureRefusal, match=reason):
        jax.jvp(admit, (p,), (jnp.ones_like(p),))


@pytest.mark.parametrize('count', [2, 3])
def test_graded_mesh_first_steps(count):
    def probe(p, devices):
        sim = fixture(p)[0]
        return sim.forward(n_steps=20, devices=devices, distributed=devices is not None,
                           checkpoint=False, skip_preflight=True).time_series[:, 0]

    p = jnp.zeros(8, jnp.float32)
    checks = []

    def single(v):
        return probe(v, None)

    def multi(v):
        return probe(v, host_devices(count))

    for read in (single, multi, jax.jit(multi)):
        y, tangent = jax.jvp(read, (p,), (jnp.ones_like(p),))
        g = jax.grad(lambda v: jnp.sum(read(v)))(p)
        assert np.isfinite(y).all() and np.isfinite(tangent).all() and np.isfinite(g).all()
        assert np.any(y) and np.any(g)
        checks.append((y, tangent, g))
    for y, tangent, g in checks[1:]:
        compare(checks[0][0], y, ulps=True, whole=True)
        compare(checks[0][1], tangent, whole=True)
        compare(checks[0][2], g, whole=True)


def passed(result, *, forward):
    report = result.report
    assert report.completed and report.ok, report
    checks = {w.name: w for w in report.witnesses}
    assert checks['W2'].ok, checks['W2']
    for key in (('WE', 'traced', 'consistency') if forward else ('WE',)):
        assert checks[key].judged and checks[key].ok, checks[key]
    np.testing.assert_array_equal(result.freqs, BINS)
    assert np.isfinite(result.s_params).all()
    if forward:
        assert np.isfinite(result.s_params_long).all()


def concrete(point, n, devices):
    results = {}
    tails = {}
    for entry in ('run', 'forward'):
        sim, grid, spec, _, _ = fixture(point)
        result = evaluate(sim, 'graded', entry, n, devices, spec=spec)
        passed(result.ringdown, forward=entry == 'forward')
        end = source_end_step([(sim._ports[0].waveform, 0.)], n,
                              field_time_step(grid.dt, sim._precision))
        assert end is not None
        tail = observable_tail(result, None, end, spec.identification_probes)
        passing_tail(tail)
        tails[entry] = tail
        ordinary = evaluate(sim, 'graded', entry, n, devices)
        compare(ordinary.time_series, result.time_series, ulps=True)
        preserved_outputs(ordinary, result)
        results[entry] = result
    parity(results['run'], results['forward'], n_user=1)
    tail_parity(tails['run'], tails['forward'])
    return results, tails


def derivatives(point, n, devices, *, checkpoint=True, jit=True, precision='float32'):
    """Completed S, both window Jacobians by reverse and forward mode, and the gradient witness."""
    def both(p):
        sim, _, spec, _, _ = scene('graded', profile=profile_arguments(p), precision=precision)
        rd = sim.forward(n_steps=n, devices=devices, distributed=devices is not None,
                         checkpoint=checkpoint, checkpoint_every=37 if checkpoint else None,
                         port_s11_freqs=BINS, ringdown=spec, skip_preflight=True).ringdown
        windows = jnp.stack([s.reshape(len(BINS)) for s in (rd.s_params, rd.s_params_long)])
        return jnp.log(jnp.abs(windows)**2 + 1e-30), rd

    p = jnp.asarray(point, dtype=jnp.dtype(precision))
    call = jax.jit(both) if jit else both
    values, pull, rd = jax.vjp(call, p, has_aux=True)
    passed(rd, forward=True)
    basis = jnp.eye(values.size, dtype=values.dtype).reshape(-1, *values.shape)
    reverse = np.asarray(jax.vmap(pull)(basis)[0]).reshape(2, len(BINS), len(p)).transpose(0, 2, 1)
    del pull
    primal, forward = jax.vmap(lambda v: jax.jvp(lambda x: call(x)[0], (p,), (v,)), out_axes=(None, 1))(
        jnp.eye(len(p), dtype=p.dtype))
    compare(values, primal, whole=True)
    forward = np.asarray(forward)
    assert reverse.shape == forward.shape == (2, 8, 3)
    assert np.isfinite(reverse).all() and np.isfinite(forward).all() and np.isfinite(values).all()
    assert np.all(np.max(np.abs(reverse), axis=1) > 0)
    witness = gradient_witness(jnp.asarray(reverse[0]), jnp.asarray(reverse[1]), against='early_start',
                               bin_axis=1, ringdown=rd)
    print('gradient', len(devices) if devices else 1, point[0], jit, checkpoint, precision, reverse.tolist(),
          'forward-reverse', (np.abs(forward - reverse).max(axis=1) / np.abs(reverse).max(axis=1)).tolist(),
          'rank', rd.report.rank, witness, flush=True)
    assert witness.judged and witness.ok, witness
    return np.asarray(values), reverse, forward, rd


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('offset', POINTS)
def test_profile_record_matches_one_device(offset, count):
    """A concrete design point: both entries, their tails and reports, against one device."""
    n = record()
    point = np.full(8, offset)
    (one, one_tails), (several, tails) = (
        concrete(point, n, devices) for devices in (None, host_devices(count)))
    for entry in ('run', 'forward'):
        parity(one[entry], several[entry], n_user=1, forward_pair=entry == 'forward')
        tail_parity(one_tails[entry], tails[entry])


@pytest.mark.parametrize('jit', [pytest.param(False, marks=pytest.mark.slow), True], ids=['eager', 'jit'])
@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('offset', [POINTS[0], pytest.param(POINTS[1], marks=pytest.mark.slow)])
def test_profile_gradient_witness(offset, count, jit):
    """The same traced request on one and several devices, each with its own witness.

    The concrete one-device S joins at the spectrum bar only: its mesh metrics are built in
    float64 and the traced ones in float32, so poles at the rounding floor differ in number.
    """
    n = gradient_record()
    point = np.full(8, offset)
    sim, _, spec, _, _ = fixture(point)
    concrete_s = evaluate(sim, 'graded', 'forward', n, None, spec=spec).ringdown
    one, several = (derivatives(point, n, devices, jit=jit)
                    for devices in (None, host_devices(count)))
    for key in ('s_params', 's_params_long'):
        compare(getattr(concrete_s, key), getattr(one[3], key), whole=True)
        compare(getattr(one[3], key), getattr(several[3], key), whole=True)
    report_parity(one[3].report, several[3].report)
    for mode in (1, 2):
        for window in range(2):
            compare(one[mode][window], several[mode][window], whole=True)


@pytest.mark.parametrize('offset', [POINTS[0], pytest.param(POINTS[1], marks=pytest.mark.slow)])
def test_profile_forward_and_reverse_gradients_agree(offset):
    """Forward and checkpointed reverse derivatives, in the precision that resolves the bar."""
    with enable_x64(True):
        _, reverse, forward, _ = derivatives(np.full(8, offset), gradient_record(), None, precision='float64')
        assert reverse.dtype == np.float64
    for window in range(2):
        compare(reverse[window], forward[window], whole=True)


def test_checkpoints_do_not_change_the_profile_gradient():
    """A short record: without checkpoints the full one needs about 30 GB in float64."""
    def gradient(checkpoint):
        def loss(p):
            sim, *_ = scene('graded', profile=profile_arguments(p), precision='float64')
            return jnp.sum(sim.forward(n_steps=200, checkpoint=checkpoint, checkpoint_every=37 if checkpoint else None,
                                       skip_preflight=True).time_series ** 2)
        return np.asarray(jax.grad(loss)(jnp.zeros(8)))

    with enable_x64(True):
        plain, checkpointed = gradient(False), gradient(True)
    assert np.any(plain)
    np.testing.assert_allclose(checkpointed, plain, rtol=0, atol=1e-10 * np.max(np.abs(plain)))
