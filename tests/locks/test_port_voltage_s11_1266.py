"""Lumped/wire S11 on both lanes survives changes of the source's voltage units.

The lumped record left the port cell's own displacement current out and took the voltage at the full step, the
current at the half step. S now counts the cell's capacitance ``C`` and the mean of the two voltages:
``y_now = y_record / cos(w dt/2) + j Z C (2/dt) tan(w dt/2)`` with ``y = (1 - S)/(1 + S)``.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.sources import GaussianPulse

LOCK_PROVENANCE = {
    'fixture': 'tests/locks/port_voltage_s11_1266.json',
    'generator': 'same model run with rfx from git archive f43641a1',
    'commit': 'f43641a1', 'date': '2026-10-03', 'run_id': 'local',
    'host': 'macOS, Python 3.11.2, JAX 0.10.2, CPU',
    'pinned_until': '2027-04-01',
}
FREQS = np.array([4e9, 6e9, 8e9])


EPS_0 = 8.8541878128e-12
PORT_CELL = {'uniform': (.001, .001, .001), 'graded': (.0005, .0004, .001)}


def reference(lane):
    record = json.loads(Path(__file__).with_name('port_voltage_s11_1266.json').read_text())[f"lumped_{lane}"]
    old = (np.asarray(record['real']) + 1j*np.asarray(record['imag']))[0, 0]
    dx, dy, dz = PORT_CELL[lane]
    dt = .99/(299792458*np.sqrt(dx**-2 + dy**-2 + dz**-2))
    half_step = np.pi*FREQS*dt
    y = (1-old)/(1+old)/np.cos(half_step) + 1j*50.*EPS_0*dx*dy/dz*2/dt*np.tan(half_step)
    return (1-y)/(1+y)


def assert_locked(got, expected):
    assert np.max(np.abs(got-expected)) <= 1e-5*np.max(np.abs(expected))


def measure(lane, kind, volts=1.):
    domain = (.0173, .0147, .0162)
    h = .001
    profiles = {}
    if lane == 'graded':
        profiles = {f'd{a}_profile': np.r_[h, np.full(int(np.ceil((length-2*h)/step)), step), h]
                    for a, length, step in zip('xy', domain, (.0005, .0004))}
        profiles['dz_profile'] = np.full(int(np.ceil(domain[2]/h)), h)
    sim = Simulation(freq_max=20e9, domain=(domain[0], domain[1], float(np.sum(profiles["dz_profile"]))) if lane == "graded" else domain, dx=h, cpml_layers=3,
                     boundary=BoundarySpec(x=Boundary('pec', 'cpml'),
                         y=Boundary('cpml', 'cpml'), z=Boundary('cpml', 'cpml')),
                     **({"snap": "declared"} if lane == "graded" else {}), **profiles)
    sim.add_port((.0063, .0052, .0044), 'ez', impedance=50., extent=.0023 if kind == 'wire' else None,
                 waveform=GaussianPulse(f0=8e9, bandwidth=.9, amplitude=volts))
    sim.add_probe((.0091, .0073, .0062), 'ez')
    sim.add_flux_monitor(axis='x', coordinate=.0101, freqs=FREQS, name='power')
    dt = float(sim._build_nonuniform_grid().dt) if profiles else .99*h/(299792458*np.sqrt(3))
    if lane == 'graded' and kind == 'lumped':
        result = sim.forward(n_steps=round(8e-10/dt), port_s11_freqs=FREQS,
                             skip_preflight=True)
    else:
        result = sim.run(n_steps=round(8e-10/dt), compute_s_params=True,
                         s_param_freqs=FREQS, skip_preflight=True)
    return np.asarray(result.s_params)


@pytest.mark.parametrize('lane', ['uniform', 'graded'])
def test_wire_s11_is_that_of_a_lossless_gap_at_any_voltage(lane):
    """The wire radiates less than 1e-3 of the port's power: |S11| = 1, and its phase is that of a small capacitor.

    A wrong unit of the drive by a share k moves |S11| by 2 k.
    """
    s11, strong = measure(lane, "wire")[0, 0], measure(lane, "wire", volts=1e3)[0, 0]
    np.testing.assert_allclose(np.abs(s11), 1., rtol=0, atol=6e-4)
    capacitance = np.tan(-np.angle(s11)/2)/(2*np.pi*FREQS*50.)
    assert np.all(capacitance > 0) and np.ptp(capacitance) <= .1*capacitance.mean()
    np.testing.assert_allclose(strong, s11, rtol=0, atol=2e-6)


@pytest.mark.parametrize('lane', ['uniform', 'graded'])
def test_lumped_s11_survives_source_voltage_units(lane):
    assert_locked(measure(lane, "lumped")[0, 0], reference(lane))


@pytest.mark.parametrize('lane', ['uniform', 'graded'])
def test_lock_rejects_a_change_of_one_in_ten_thousand(lane):
    expected = reference(lane)
    changed = expected.copy()
    changed.flat[0] += 1e-4*np.max(np.abs(expected))
    with pytest.raises(AssertionError):
        assert_locked(changed, expected)
