"""Traced voltage drives from sampled tables through field and port readout."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import GaussianPulse, ModulatedGaussian, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.yee import EPS_0, MU_0, MaterialArrays
from rfx.errors import AccuracyWarning
from rfx.grid import C0
from rfx.model.coax_stamp import PTFE_EPS_R, _tem_incident_tables
from rfx.ringdown import RingdownSpec
from rfx.sources.port_drive import port_drive_waveform
from rfx.sources.sources import CustomWaveform, LumpedPort, setup_lumped_port, setup_wire_port, wire_port_from_entry


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Drive:
    amplitude: float
    delay: float
    phase: float
    f0: float
    delta_omega: float
    t0: float

    def __call__(self, t):
        x = t - self.delay - self.t0
        envelope = jnp.exp(-0.5 * (x * self.delta_omega) ** 2)
        carrier = jnp.sin(2 * jnp.pi * self.f0 * x + self.phase)
        return jnp.where(t >= self.delay, self.amplitude * envelope * carrier, 0.)


STEPS = 160
PORTS = [('lumped', False), ('wire', False), ('lumped', True), ('wire', True), ('coax', False)]
cases = pytest.mark.parametrize('kind,graded', PORTS)
pulses = pytest.mark.parametrize('pulse', [Drive, ModulatedGaussian, GaussianPulse])


def _parameters(pulse, dtype=jnp.float32):
    values = ((.75, 5.25e-12, .37, 9e9, 4e10, 45e-12) if pulse is Drive
              else (.75, 9e9, .95))
    return jnp.asarray(values, dtype=dtype)


def _waveform(pulse, p):
    if pulse is Drive:
        return Drive(*p)
    return pulse(amplitude=p[0], f0=p[1], bandwidth=p[2], cutoff=3.)


def _scene(kind, graded, first, second=None):
    if kind == 'coax':
        sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=.0005,
                         boundary='cpml', cpml_layers=4, snap='declared')
        sim.add_coaxial_port((.006, .006, .002), pin_length=0., waveform=first)
        if second is not None:
            sim.add_source((.007, .006, .040), 'ex', waveform=second, amplitude_kind='field')
        sim.add_probe((.007, .006, .0365), 'ex')
        for side in (.007, .0045):
            for along in (.005, .0055, .006, .0065, .007):
                sim.add_probe((side, along, .0365), 'hy')
                sim.add_probe((along, side, .0365), 'hx')
        return sim
    mesh = {'dz_profile': np.array([.001, .0008, .0012, .001, .001, .001])} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.008, .008, .006), dx=.001, boundary='pec', **mesh)
    extent = .002 if kind == 'wire' else None
    sim.add_port((.002, .003, .001), extent=extent, waveform=first)
    if second is not None:
        sim.add_port((.006, .004, .001), extent=extent, waveform=second)
    return sim.add_probe((.003, .004, .002), 'ez')


def _run(sim):
    return sim.run(n_steps=STEPS, skip_preflight=True, compute_s_params=False)


def _forward(sim):
    return sim.forward(n_steps=STEPS, skip_preflight=True, checkpoint=False)


def _observations(result):
    """Use the voltage ladder and a square Ampere loop at its last plane for coax."""
    record, = result.sparam_time_records
    series = result.time_series
    if record.kind == 'coax':
        sides = series[:, 1:].reshape(STEPS, 2, 5, 2)
        circulation = (sides[..., 0] - sides[..., 1]).sum(axis=2)
        current = .0005 * (circulation[:, 0] - circulation[:, 1])
        return series, record.samples, current
    return series, record['V'], record['I']


def _per_step(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    peak = np.max(np.abs(b), axis=0)
    assert np.all(np.isfinite(peak)) and np.any(peak > 0)
    assert np.all(np.abs(a.astype(float) - b) <= 9 * np.spacing(peak))


def _summed(actual, expected):
    """A field or a port record at step n sums the response to every drive sample up to n."""
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    peak = np.max(np.abs(b), axis=0)
    assert np.all(np.isfinite(peak)) and np.any(peak > 0)
    assert np.all(np.abs(a.astype(float) - b) <= 1e-4 * peak)


@cases
@pulses
def test_port_waveform_primal(kind, graded, pulse):
    p = _parameters(pulse)

    def scene(x):
        return _scene(kind, graded, _waveform(pulse, x))

    def observe(x):
        return _observations(_forward(scene(x)))

    plain = _observations(_run(scene(p)))
    forward = observe(p)
    traced, _ = jax.jvp(observe, (p,), (jnp.ones_like(p),))
    tables, _ = _tables(kind, graded, pulse, p)
    _per_step(jax.jvp(tables, (p,), (jnp.ones_like(p),))[0].T, tables(p).T)
    for ref, same, primal in zip(plain, forward, traced, strict=True):
        assert ref.shape == same.shape and ref.dtype == same.dtype
        assert np.asarray(ref).tobytes() == np.asarray(same).tobytes()
        _summed(primal, ref)


def _jacobian(pulse, p, t, np=np):
    """Rows are times, columns follow _parameters, away from the delay jump."""
    a = p[0]
    if pulse is Drive:
        _, delay, phase, f, width, t0 = p
        x = t - delay - t0
        angle = 2 * np.pi * f * x + phase
        env = np.where(t >= delay, np.exp(-.5 * (x * width) ** 2), 0.)
        unit = env * np.sin(angle)
        dphase = a * env * np.cos(angle)
        ddelay = a * unit * width**2 * x - 2 * np.pi * f * dphase
        return np.column_stack((unit, ddelay, dphase, 2 * np.pi * x * dphase,
                                -a * unit * width * x**2, ddelay))
    _, f, bandwidth = p
    c = 3.
    u = np.pi * f * bandwidth * t
    x = u - c
    env = np.exp(-x**2)
    if pulse is ModulatedGaussian:
        angle = 2 * np.pi * f * t
        unit = env * np.sin(angle)
        du = -2 * x * unit
        carrier = 2 * np.pi * t * env * np.cos(angle)
    else:
        onset = np.exp(-c**2 - u**2)
        poly = 2*c + (4*c**2 - 2)*u - 4*c*u**2 - 4*c**2*u**3
        slope = 4*c**2 - 2 - 8*c*u - 12*c**2*u**2
        unit = -2*x*env - onset*poly
        du = (4*x**2 - 2)*env + onset*(2*u*poly - slope)
        carrier = 0.
    return np.column_stack((unit, a * (du * u / f + carrier), a * du * u / bandwidth))


def _tables(kind, graded, pulse, p):
    sim = _scene(kind, graded, _waveform(pulse, p))
    grid = sim._build_realized_grid()
    dt = float(grid.dt)
    if kind == 'coax':
        z = np.sqrt(MU_0 / (PTFE_EPS_R * EPS_0))
        offset = (dt + grid.dx * np.sqrt(PTFE_EPS_R) / C0) / 2
        t = np.arange(STEPS, dtype=np.float32) * np.float32(dt)
        h = t + np.float32(offset)

        def tables(x):
            return jnp.stack(_tem_incident_tables(
                _waveform(pulse, x), STEPS, dt, grid.dx, PTFE_EPS_R, z))

        return tables, [(t.astype(float), 1.), (h.astype(float), 1. / float(np.float32(z)))]

    entry, = sim._ports
    ones = jnp.ones(grid.shape)
    materials = MaterialArrays(ones, jnp.zeros_like(ones), ones)
    if kind == 'wire':
        port = wire_port_from_entry(entry)
        materials = setup_wire_port(grid, port, materials)
    else:
        port = LumpedPort(entry.position, entry.component, entry.impedance, entry.waveform)
        materials = setup_lumped_port(grid, port, materials)
    stamps = port._drive_stamps
    assert len(stamps) == (2 if kind == 'wire' else 1)

    def tables(x):
        return jnp.stack([port_drive_waveform(
            grid, cell, entry.component, _waveform(pulse, x), STEPS, materials,
            sigma_port=sigma, unit_field=field) for cell, (sigma, field) in stamps.items()])

    t = np.arange(STEPS) * dt
    return tables, [(t, dt * sigma * field / (EPS_0 + .5 * dt * sigma))
                    for sigma, field in stamps.values()]


@cases
@pulses
def test_injected_table_jacobian(kind, graded, pulse):
    with jax.enable_x64(True):
        p = _parameters(pulse, jnp.float64)
        tables, timing = _tables(kind, graded, pulse, p)
        expected = np.stack([scale * _jacobian(pulse, np.asarray(p), t) for t, scale in timing])
        columns = jax.vmap(lambda v: jax.jvp(tables, (p,), (v,))[1])(jnp.eye(p.size))
        values, pullback = jax.vjp(tables, p)
        assert values.dtype == jnp.float64
        rows, = jax.vmap(pullback)(jnp.eye(values.size).reshape(-1, *values.shape))
        peaks = np.max(np.abs(expected), axis=1)
        assert np.all(peaks > 0)
        for jac in (np.moveaxis(np.asarray(columns), 0, -1), np.asarray(rows).reshape(expected.shape)):
            assert np.all(np.max(np.abs(jac - expected), axis=1) <= 1e-12 * peaks)


@cases
@pulses
def test_amplitude_linearity(kind, graded, pulse):
    """Coax admits one port, so the second independent drive is a soft source."""
    p = _parameters(pulse)

    def scene(a, b):
        first = _waveform(pulse, p.at[0].set(a))
        second = _waveform(pulse, p.at[0].set(b))
        return _scene(kind, graded, first, second)

    def probe(a):
        return _forward(scene(a, -4e5 if kind == 'coax' else -.4)).time_series[:, 0]

    driven, tangent = jax.jvp(probe, (p[0],), (jnp.float32(1),))
    reference = _run(scene(1., 0.)).time_series[:, 0]
    assert not np.allclose(driven, p[0] * reference, rtol=1e-4, atol=0.)
    _summed(tangent, reference)
    slope = jax.jit(jax.grad(lambda a: jnp.vdot(probe(a), reference)))(p[0])
    np.testing.assert_allclose(slope, np.vdot(reference, reference), rtol=1e-4, atol=0.)


@cases
@pulses
def test_derivative_drives_the_fields(kind, graded, pulse):
    """The fields are linear in the drive, so dw/dp as the drive gives the tangent."""
    p = _parameters(pulse)
    step = p * jnp.asarray((.9, -.7, .8, -.3, .6, .5)[:p.size], dtype=p.dtype)

    def along(t):
        return (_jacobian(pulse, p, t[None], jnp) @ step)[0]

    def probe(x):
        return _forward(_scene(kind, graded, _waveform(pulse, x))).time_series[:, 0]

    _, tangent = jax.jvp(probe, (p,), (step,))
    reference = np.asarray(_run(_scene(kind, graded, CustomWaveform(along))).time_series[:, 0])
    peak = np.max(np.abs(reference))
    assert peak > 0 and np.max(np.abs(tangent - reference)) <= 1e-4 * peak


@cases
@pulses
def test_reflection_ignores_the_amplitude(kind, graded, pulse):
    """V and I both scale with the drive; a normalisation cut from it would leave S / amplitude."""
    p = _parameters(pulse)

    def reflection(amplitude):
        sim = _scene(kind, graded, _waveform(pulse, p.at[0].set(amplitude)))
        return sim.forward(n_steps=STEPS, skip_preflight=True, checkpoint=False,
                           port_s11_freqs=np.array([8e9, 10e9])).s_params

    value, tangent = jax.jvp(reflection, (p[0],), (p[0],))
    size = np.max(np.abs(value))
    assert np.isfinite(size) and size > 0
    assert np.max(np.abs(tangent)) <= 1e-4 * size


@cases
@pytest.mark.parametrize('pulse', [ModulatedGaussian, GaussianPulse])
def test_unresolved_traced_amplitude(kind, graded, pulse):
    def solve(amplitude):
        short = pulse(9e9, bandwidth=16., amplitude=amplitude)
        other = None if kind == 'coax' else pulse(9e9, bandwidth=16.)
        sim = _scene(kind, graded, short, other)
        assert short.tau < 3 * sim._build_realized_grid().dt
        report = sim.preflight()
        name = 'add_coaxial_port(excitation)' if kind == 'coax' else 'add_port(waveform)'
        assert any(i.code == 'not_judged_traced' and '_validate_cfg_unresolved_pulse' in str(i)
                   and name in str(i) for i in report)
        unresolved = [i for i in report if i.code == 'unresolved_pulse']
        if other is None:
            assert not unresolved
        else:
            assert len(unresolved) == 1 and '0.006' in str(unresolved[0].loc)
        return _forward(sim).time_series

    _, tangent = jax.jvp(solve, (1.,), (1.,))
    assert np.isfinite(tangent).all() and np.any(tangent)


@pytest.mark.parametrize('graded', [False, True])
@pulses
def test_wire_radius_per_port(graded, pulse):
    def inspect(f0):
        drive = replace(_waveform(pulse, _parameters(pulse)), f0=f0)
        sim = _scene('wire', graded, drive, ModulatedGaussian(5.8e9))
        report = sim.preflight()
        assert any(i.code == 'not_judged_traced' and 'preflight_wire_port_radius' in str(i)
                   and 'port 0' in str(i) for i in report)
        advisory, = [str(i) for i in report if i.code == 'wire_port_no_radius']
        assert 'port 1 (ez)' in advisory and '5.8GHz' in advisory and 'port 0 (ez)' not in advisory
        return f0

    jax.jvp(inspect, (9e9,), (1.,))


@cases
@pulses
def test_traced_settling_reason(kind, graded, pulse):
    def solve(p):
        drive = _waveform(pulse, p)
        return _forward(_scene(kind, graded, drive, None if kind == 'coax' else drive))

    p = _parameters(pulse)
    with pytest.warns(AccuracyWarning, match='settling witness cannot judge: traced waveform') as caught:
        result, _ = jax.jvp(solve, (p,), (jnp.ones_like(p),))
    assert sum('traced waveform' in str(w.message) for w in caught) == 1
    assert result.settling_source_end_index is None
    reason = result.settling_witness['reason']
    assert 'traced waveform' in reason and pulse.__name__ in reason
    assert ('coaxial port[0]' if kind == 'coax' else 'port at (0.002, 0.003, 0.001)') in reason


@pytest.mark.parametrize('graded', [False, True])
@pulses
def test_ringdown_refuses_traced_wire(graded, pulse):
    def solve(p):
        sim = _scene('wire', graded, _waveform(pulse, p))
        return sim.forward(n_steps=STEPS, skip_preflight=True, ringdown=RingdownSpec(),
                           port_s11_freqs=np.array([5e9])).time_series

    p = _parameters(pulse)
    with pytest.raises(TracedStructureRefusal, match=r'forward\(ringdown=.*wire port at .*waveform samples .*traced'):
        jax.jvp(solve, (p,), (jnp.ones_like(p),))
