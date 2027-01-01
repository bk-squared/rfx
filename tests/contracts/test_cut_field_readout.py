"""Physical field samples and unconverted flux channels at a cut lid."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, GaussianPulse
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import design_to_dict, simulation_from_design
from rfx.measurement.port_power import port_power
from rfx.ringdown import RingdownSpec, identification_record
from rfx.simulation import SnapshotSpec


@pytest.mark.parametrize("method", ["run", "forward"])
@pytest.mark.parametrize("height", [5.,4.8,4.6])
def test_cut_lid_field_reads_and_flux_weight(height, method):
    h = .001
    s = Simulation(domain=(.024,.024,height*h), dx=h, freq_max=12.e9, snap="declared",
                   boundary=BoundarySpec(x="pec", y="pec", z=Boundary("pec","pec",conformal=True)))
    s.add_source((.006,.012,.002), "ez", amplitude_kind="current",
                 waveform=GaussianPulse(f0=8.83e9, bandwidth=.3, amplitude=1.e-6))
    for k in range(5):
        s.add_probe((.018,.012,(k+.5)*h), "ez")
    courant = .99/np.sqrt(3)
    f = 299792458.*np.arcsin(courant*np.sqrt(2)*np.sin(np.pi/48))/(np.pi*h*courant)
    freqs = jnp.array([f])
    s.add_dft_plane_probe(axis="x", coordinate=.018, component="ez", freqs=freqs,
                          region=(12,13,0,5), name="field")
    s.add_flux_monitor(axis="x", coordinate=.018, freqs=freqs, name="flow")
    snap = SnapshotSpec(components=("ez",), interval=1, slice_axis=0, slice_index=18)
    r = getattr(s, method)(n_steps=8192, snapshot=snap)
    dt = float(s.freeze_mesh().dt)

    def mode(samples, step):
        turn = np.exp(-2j*np.pi*f*dt*step*np.arange(len(samples)))
        return abs((np.hanning(len(samples))*turn) @ samples)

    v = mode(np.asarray(r.time_series)[-4096:, :5], 1)
    assert v[0] > 0.
    np.testing.assert_allclose(v/v[0], 1., atol=.001, rtol=0)
    frames = np.asarray(r.snapshots["ez"])[-4096:,12,:5]
    rms = mode(frames, 1)
    np.testing.assert_allclose(rms/rms[0], 1., atol=.001, rtol=0)
    plane = np.asarray(r.dft_planes["field"].accumulator)[0,0,:]
    assert abs(plane[0]) > 0.
    np.testing.assert_allclose(abs(plane/plane[0]), 1., atol=.001, rtol=0)
    raw = np.asarray(r.flux_monitors["flow"].e2_dft)[0,12,:5]
    expected = np.array([1.,1.,1.,1.,height-4])
    np.testing.assert_allclose(raw/raw[0], expected*(plane/plane[0]), atol=2.e-5, rtol=0)
    from rfx.measurement.cut_fields import edge_voltage_plane
    stored = np.asarray(edge_voltage_plane(r.dft_planes["field"]))[0,0,:]
    np.testing.assert_allclose(stored/abs(raw).max(), raw/abs(raw).max(), atol=2.e-5, rtol=0)


@pytest.mark.parametrize("method", ["run", "forward"])
def test_port_meter_keeps_the_voltage_of_a_cut_edge(method):
    h, height = .001, 4.6
    s = Simulation(domain=(.024,.024,height*h), dx=h, freq_max=12.e9, snap="declared",
                   boundary=BoundarySpec(x="pec", y="pec", z=Boundary("pec","pec",conformal=True)))
    at = (.012,.012,4.5*h)
    s.add_port(at, "ez", impedance=50., waveform=GaussianPulse(f0=8.e9, bandwidth=.5))
    s.add_probe(at, "ez")
    port_power(s)
    field, voltage = np.asarray(getattr(s, method)(n_steps=400).time_series).T
    assert abs(field).max() > 0.
    np.testing.assert_allclose(voltage/abs(field).max(), .6*field/abs(field).max(), atol=1.e-5, rtol=0)


def _cut_lid(height=4.6, **walls):
    h = .001
    return Simulation(domain=(.012,.012,height*h), dx=h, freq_max=12.e9, snap="declared",
                      boundary=BoundarySpec(**{"x": "pec", "y": "pec", **walls}, z=Boundary("pec","pec",conformal=True)))


def _impulse(t):
    return jnp.where(t == 0, 1., 0.)


@pytest.mark.parametrize("method", ["run", "forward"])
def test_a_field_source_adds_a_field_on_a_cut_edge(method):
    s = _cut_lid()
    for k in (2, 4):
        at = (.006, .006, (k+.5)*.001)
        s.add_source(at, "ez", amplitude_kind="field", waveform=_impulse)
        s.add_probe(at, "ez")
    s.add_dft_plane_probe(axis="x", coordinate=.006, component="ez", freqs=jnp.array([5.e9]), name="read")
    r = getattr(s, method)(n_steps=1, skip_preflight=True,
                           snapshot=SnapshotSpec(components=("ez",), interval=1, slice_axis=0, slice_index=6))
    np.testing.assert_allclose(np.asarray(r.time_series)[0], 1., rtol=1.e-6)
    np.testing.assert_allclose(np.asarray(r.snapshots["ez"])[0, 6, [2, 4]], 1., rtol=1.e-6)
    plane = np.asarray(r.dft_planes["read"].accumulator)[0, 6, [2, 4]]
    np.testing.assert_allclose(plane[1]/plane[0], 1., rtol=1.e-6)


@pytest.mark.parametrize("whole", [lambda t: jnp.where(t == 0, 1, 0), lambda t: t == 0])
def test_an_integer_or_boolean_impulse_on_a_cut_edge_keeps_its_size(whole):
    s, at = _cut_lid(), (.006, .006, .0045)
    s.add_source(at, "ez", amplitude_kind="field", waveform=whole)
    s.add_probe(at, "ez")
    np.testing.assert_allclose(np.asarray(s.forward(n_steps=1, skip_preflight=True).time_series), 1., rtol=1.e-6)


@pytest.mark.parametrize("method", ["run", "forward"])
def test_a_floquet_plane_across_a_cut_edge_launches_one_field(method):
    h = .001
    s = Simulation(domain=(.006, .006, .024), dx=h, freq_max=12.e9, snap="declared",
                   boundary=BoundarySpec(x="periodic", y="periodic", z=Boundary("pec", "pec", conformal=True)))
    s.add(Box((1.6*h, 0., 6.*h), (2.6*h, .006, 18.*h)), material="pec")
    s.add_floquet_port(12.*h, axis="z", polarization="te", f0=8.e9, bandwidth=.8, amplitude=1.)
    for i in range(6):
        s.add_probe(((i+.5)*h, .003, 12.*h), "ex")
    y = np.asarray(getattr(s, method)(n_steps=2, skip_preflight=True).time_series)[1]
    assert abs(y[0]) > 0.
    np.testing.assert_allclose(y/y[0], 1., rtol=1.e-6)


@pytest.mark.parametrize("method", ["run", "forward"])
def test_an_identification_probe_on_a_port_edge_returns_the_field(method):
    s = _cut_lid()
    s.add_port((.006,.006,.002), "ez", impedance=50., extent=.0026,
               waveform=GaussianPulse(f0=8.e9, bandwidth=.7))
    points = tuple(((x,.006,.0045), "ez") for x in (.006,.007))
    for at, component in points:
        s.add_probe(at, component)
    freqs = {"s_param_freqs" if method == "run" else "port_s11_freqs": np.linspace(5.e9, 11.e9, 7)}
    r = getattr(s, method)(n_steps=650, skip_preflight=True,
                           ringdown=RingdownSpec(identification_probes=points), **freqs)
    assert all(w.ok for w in r.ringdown.report.witnesses if w.name in ("W0", "W1"))
    field = np.asarray(r.time_series)
    assert abs(field).max() > 0.
    np.testing.assert_allclose(identification_record(r).series[:, -2:], field, rtol=0, atol=1.e-6*abs(field).max())


def test_a_design_document_keeps_the_voltage_of_a_port_meter():
    s = _cut_lid()
    at = (.006,.006,.0045)
    s.add_port(at, "ez", impedance=50., waveform=GaussianPulse(f0=8.e9, bandwidth=.8))
    s.add_probe(at, "ez")
    port_power(s)
    document = design_to_dict(s)
    assert [p.get("edge_voltage", False) for p in document["observables"]["probes"]] == [False, True]
    copy = simulation_from_design(document)
    assert design_to_dict(copy) == document
    here, there = (np.asarray(m.forward(n_steps=120, skip_preflight=True).time_series) for m in (s, copy))
    assert abs(here).max() > 0.
    np.testing.assert_array_equal(there, here)


@pytest.mark.parametrize("method", ["run", "forward"])
def test_ringdown_rebuilds_the_port_of_a_cut_edge(method):
    h, height = .001, 4.6
    s = Simulation(domain=(.024,.024,height*h), dx=h, freq_max=12.e9, snap="declared",
                   boundary=BoundarySpec(x="pec", y="pec", z=Boundary("pec","pec",conformal=True)))
    s.add_port((.012,.012,2*h), "ez", impedance=50., extent=(height-2)*h,
               waveform=GaussianPulse(f0=8.e9, bandwidth=.5))
    freqs = {"run": "s_param_freqs", "forward": "port_s11_freqs"}[method]
    r = getattr(s, method)(n_steps=1500, skip_preflight=True, ringdown=RingdownSpec(),
                           **{freqs: np.linspace(5.e9, 11.e9, 7)})
    rebuilt = {w.name: w for w in r.ringdown.report.witnesses}["W0"]
    assert rebuilt.ok, rebuilt.rule


def _cut_run(run, waveform, height, n_steps, **kwargs):
    """One cut Ez edge, 60 % open, driven through the low-level entry without its open fractions."""
    import rfx
    from rfx.core.yee import init_materials
    from rfx.geometry.conformal import conformal_eps_correction
    grid = Simulation(freq_max=10e9, domain=(.012,)*3, dx=.001, boundary="pec")._build_grid()
    materials = init_materials(grid.shape)
    weights = [jnp.ones(grid.shape), jnp.ones(grid.shape), jnp.ones(grid.shape).at[:, :, 6].set(.6)]
    source = rfx.make_source(grid, (.006, .006, height), "ez", waveform, n_steps, amplitude_kind="field")
    return grid, run(grid, materials, n_steps, sources=[source], probes=[rfx.make_probe(grid, (.006,)*3, "ez")],
                     conformal_weights=tuple(weights), aniso_eps=conformal_eps_correction(materials.eps_r, *weights),
                     **kwargs)


def test_the_low_level_run_adds_and_shows_fields_on_a_cut_edge():
    """A source built without the open fractions adds its field, and the stopping rule sees the field that is returned."""
    import rfx
    seen = []

    def step(height, waveform=_impulse):
        return np.asarray(_cut_run(
            rfx.run, waveform, height, 6, stop_interval=3,
            stop_fn=lambda n, peek: bool(seen.append(np.asarray(peek().time_series))))[1].time_series)

    first = step(.006)
    np.testing.assert_allclose(first[0], 1., rtol=1e-6)
    for whole in (lambda t: jnp.where(t == 0, 1, 0), lambda t: t == 0):
        np.testing.assert_array_equal(step(.006, whole), first)
    record = step(.005)
    assert abs(record).max() > .1
    np.testing.assert_array_equal(seen[-1], record)


@pytest.mark.parametrize("entry", ["run", "run_until_decay"])
def test_the_samples_of_a_plane_give_its_spectrum_on_a_cut_edge(entry):
    import rfx
    from rfx.measurement.cut_fields import edge_voltage_plane, edge_voltage_records
    from rfx.measurement.probes import init_dft_plane_probe
    from rfx.simulation import run_until_decay

    n, f = 40, 5e9
    plane = init_dft_plane_probe(0, 6, "ez", jnp.array([f]), (13, 13, 13), region=(5, 8, 5, 8))
    planes = dict(dft_planes=[plane, plane], record_dft=(False, True))
    run = rfx.run if entry == "run" else (lambda grid, materials, n_steps, **kw: run_until_decay(
        grid, materials, max_steps=n_steps, min_steps=n_steps, check_interval=20, decay_by=1e-30, **kw))
    grid, result = _cut_run(run, _impulse, .005, n, **planes)
    (samples,), field = result.dft_time_records, result.dft_planes[1]
    np.testing.assert_array_equal(samples[:, 1, 1], np.asarray(result.time_series)[:, 0])
    turn = grid.dt*np.exp(-2j*np.pi*f*grid.dt*np.arange(1, n + 1))
    spectrum = np.asarray(field.accumulator)[0]
    np.testing.assert_allclose(np.tensordot(turn, np.asarray(samples), 1), spectrum, atol=1e-5*abs(spectrum).max())
    volts = edge_voltage_records({"field": samples}, {"field": field})["field"]
    np.testing.assert_allclose(np.tensordot(turn, np.asarray(volts), 1), np.asarray(edge_voltage_plane(field))[0],
                               atol=1e-5*abs(spectrum).max())
    np.testing.assert_allclose(volts[:, 1, 1], .6*np.asarray(samples)[:, 1, 1], rtol=1e-6)
