from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.antenna import _total_radiated_power
from rfx.boundaries.spec import BoundarySpec
from tests._interior_tem_line import build


CENTER = (.006,) * 3


@pytest.mark.parametrize("graded", [False, True], ids=["uniform-three", "graded-unequal"])
def test_lossless_dipole_power_balance(graded):
    profiles = {}
    if graded:
        side = [1.125] * 6 + [.9375] * 4 + [.75] * 8
        xy = np.array(side + side[::-1]) * 1e-3
        z = xy.copy()
        z[len(side):len(side) + 2] = [.675e-3, .825e-3]
        profiles = dict(dx_profile=xy, dy_profile=xy, dz_profile=z)
        size, dx, layers, duration = .033, .001125, 8, 2.5e-9
    else:
        size, dx, layers, duration = .023, .0005, 12, 1.5e-9
    sim = rfx.Simulation(freq_max=9e9, domain=(size,) * 3, dx=dx, boundary="cpml",
                         cpml_layers=layers, **profiles)
    c = size / 2
    for lo, hi in [(-.003, 0.), (.0015, .0045)]:
        sim.add(rfx.PolylineWire(((c, c, c + lo), (c, c, c + hi)), radius=0.), material="pec")
    sim.add_port((c,) * 3, "ez", impedance=50., extent=.0015,
                 waveform=rfx.GaussianPulse(f0=6e9, bandwidth=.8))
    freqs = np.linspace(4e9, 8e9, 9)
    sim.add_ntff_box((c - .0105,) * 3, (c + .0105,) * 3, freqs=freqs)
    meter = rfx.port_power(sim)
    steps = int(np.ceil(duration / float(sim._build_realized_grid().dt)))
    result = sim.run(n_steps=steps, compute_s_params=not graded,
                     s_param_freqs=None if graded else freqs, skip_preflight=True)
    assert result.time_series.shape[1] == 1 + (2 if graded else 3)
    ff = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid,
                               np.linspace(0, np.pi, 25), np.linspace(0, 2*np.pi, 36, endpoint=False))
    radiated = _total_radiated_power(ff)
    power = meter(result, freqs)
    np.testing.assert_array_equal(power.freqs, freqs)
    assert power.accepted.dtype == np.float64
    assert np.all(radiated > 0)
    np.testing.assert_allclose(power.accepted, radiated, rtol=.01, atol=0.)
    if not graded:
        (_, accs), = result.wire_port_sparams
        voltage = np.asarray(accs[3], np.complex128).ravel()
        middle_current = np.asarray(accs[1], np.complex128).ravel()
        estimate = .5 * np.real(voltage * middle_current.conj())
        assert np.max(estimate / radiated - 1) > .02


def test_lumped_port_mismatch():
    sim, _ = build("lumped", load="open")
    freqs = np.array([2.5e9, 5e9, 7.5e9])
    meter = rfx.port_power(sim)
    result = sim.run(n_steps=1600, compute_s_params=True, s_param_freqs=freqs, skip_preflight=True)
    power = meter(result, freqs)
    s11 = np.asarray(result.s_params)[0, 0]
    assert np.all(power.available > 0)
    port = sim._ports[0]
    dt = float(result.dt)
    k = np.arange(len(result.time_series))
    drive = np.asarray(port.waveform(jnp.asarray(k, dtype=jnp.float32) * dt), np.float64)
    vs = -dt * (np.exp(-2j * np.pi * np.outer(freqs, (k + .5) * dt)) @ drive)
    half_step = np.cos(np.pi * freqs * dt)
    np.testing.assert_allclose(power.available * half_step, abs(vs)**2 / (8 * port.impedance), rtol=1e-6, atol=0.)
    np.testing.assert_allclose(power.accepted, power.available * (1 - abs(s11)**2), rtol=.01, atol=0.)


def _box(boundary="cpml", **kwargs):
    return rfx.Simulation(freq_max=30e9, domain=(.012,) * 3, dx=.001,
                          boundary=boundary, cpml_layers=3, **kwargs)


def _driven(**kwargs):
    sim = _box(**kwargs)
    sim.add_port(CENTER, "ez", waveform=rfx.GaussianPulse(f0=15e9, bandwidth=.8))
    return sim


def test_accepted_power_permittivity_gradient():
    with jax.enable_x64():
        sim = _driven(precision="float64")
        grid = sim._build_grid()
        cell = grid.position_to_index((.007, .006, .006))
        meter = rfx.port_power(sim)

        def objective(eps_r):
            eps = jnp.ones(grid.shape, dtype=jnp.float64).at[cell].set(eps_r)
            result = sim.forward(eps_override=eps, n_steps=160, skip_preflight=True)
            return meter(result, np.array([15e9])).accepted[0]

        ad = float(jax.grad(objective)(2.))
        h = 1e-3
        fd = (float(objective(2. + h)) - float(objective(2. - h))) / (2 * h)
        assert np.isfinite(fd) and fd != 0
        np.testing.assert_allclose(ad, fd, rtol=.01, atol=0.)


def test_passive_port_and_existing_probes():
    sim = _driven()
    load = (.006, .008, .006)
    sim.add_port(load, "ez", impedance=75., excite=False)
    sim.add_probe(CENTER, "ex")
    sim.add_probe(load, "ez")
    before = sim.forward(n_steps=160, skip_preflight=True)
    meter = rfx.port_power(sim, port=1)
    result = sim.forward(n_steps=160, skip_preflight=True)
    assert result.time_series.shape == (160, 3)
    np.testing.assert_array_equal(result.time_series[:, :2], before.time_series)
    f, dt = 15e9, float(result.dt)
    power = meter(result, [f])
    field = np.asarray(before.time_series[:, 1], np.float64)
    phase = np.exp(-2j * np.pi * f * (np.arange(len(field)) + 1) * dt)
    voltage = -.001 * dt * np.dot(field, phase)
    assert power.available[0] == 0 and power.accepted[0] < 0
    np.testing.assert_allclose(power.accepted[0], -.5 * abs(voltage)**2 * np.cos(np.pi * f * dt) / 75., rtol=1e-10, atol=0.)


@pytest.mark.parametrize("solve", ["forward", "run"])
def test_a_model_without_probes_keeps_a_column_per_port(solve):
    sim = _driven()
    sim.add_port((.006, .008, .006), "ez", excite=False)
    before = sim.forward(n_steps=60, skip_preflight=True).time_series
    meter = rfx.port_power(sim, port=1)
    result = getattr(sim, solve)(n_steps=60, skip_preflight=True, **({"compute_s_params": False} if solve == "run" else {}))
    assert before.shape == (60, 2) and result.time_series.shape == (60, 3)
    np.testing.assert_allclose(result.time_series[:, :2], before, rtol=1e-5, atol=1e-6 * float(abs(before).max()))
    assert meter(result, [15e9]).accepted[0] < 0


@pytest.mark.parametrize("traced", [False, True])
def test_metal_over_a_port_cell_after_attaching(traced):
    sim = _box()
    sim.add_port((.006, .006, .004), "ez", extent=.003, waveform=rfx.GaussianPulse(f0=15e9, bandwidth=.8))
    meter = rfx.port_power(sim)
    grid = sim._build_grid()
    mask = jnp.zeros(grid.shape, bool).at[grid.position_to_index((.006, .006, .005))].set(True)

    def accepted(mask):
        result = sim.forward(n_steps=60, skip_preflight=True, pec_mask_override=mask)

        def read(series, f):
            return meter(result._replace(time_series=series), f).accepted

        found = (jax.jit(read) if traced else read)(result.time_series, jnp.array([15e9]))
        jax.block_until_ready(found)
        jax.effects_barrier()
        return found

    assert np.isfinite(accepted(None)).all()
    with pytest.raises(Exception, match="without a field"):
        accepted(mask)
    sim.add(rfx.Box((.001, .001, .001), (.002, .002, .002)), material="pec")
    with pytest.raises(ValueError, match="changed after"):
        accepted(None)


@pytest.mark.parametrize("declare", [
    lambda s: s.add_source(CENTER, "ez", amplitude_kind="current"),
    lambda s: s.add_coaxial_port((.006, .006, .012)),
    lambda s: s.add_msl_port(CENTER, width=.002, height=.001),
    lambda s: s.add_waveguide_port(.003),
], ids=["soft", "coaxial", "microstrip", "waveguide"])
def test_unsupported_port(declare):
    sim = _box()
    declare(sim)
    with pytest.raises(ValueError, match="lumped or wire"):
        rfx.port_power(sim)


def test_radius_port_skips_shorted_edge():
    sim = _box()
    sim.add(rfx.PolylineWire((CENTER, (.007, .006, .006)), radius=0.), material="pec")
    sim.add_port(CENTER, "ex", extent=.003, radius=.0001)
    rfx.port_power(sim)
    grid = sim._build_grid()
    assert [(p.component, grid.position_to_index(p.position)) for p in sim._probes] == [
        ("ex", grid.position_to_index((x, .006, .006))) for x in (.006, .007, .008)]


def test_unresolvable_probe_edge(monkeypatch):
    sim = _driven()
    monkeypatch.setattr("rfx.measurement.port_power.field_index", lambda *a, **kw: (0, 0, 0))
    with pytest.raises(ValueError, match="cannot resolve"):
        rfx.port_power(sim)
    assert not sim._probes


def test_port_on_pmc_face():
    sim = _box(boundary=BoundarySpec(x="pmc", y="pec", z="pec"))
    sim.add_port((0., .006, .006), "ez")
    with pytest.raises(ValueError, match="PMC"):
        rfx.port_power(sim)


def test_subgridding():
    sim = _driven(boundary="pec")
    sim.add_refinement((.003, .009), ratio=2)
    with pytest.raises(ValueError, match="subgridding"):
        rfx.port_power(sim)


def test_derated_time_step():
    with pytest.raises(ValueError, match="stencil_order"):
        rfx.port_power(_driven(boundary="pec", stencil_order=4))


@pytest.fixture
def attached():
    sim = _driven()
    meter = rfx.port_power(sim)
    grid = sim._build_grid()
    result = rfx.ForwardResult(time_series=np.zeros((2, 2)), grid=grid, dt=grid.dt)
    return sim, meter, result


def test_wrong_result(attached):
    _, meter, result = attached
    with pytest.raises(ValueError, match="grid shape"):
        meter(result._replace(grid=SimpleNamespace(shape=(1, 2, 3), dt=result.dt)), [15e9])
    with pytest.raises(ValueError, match="dt"):
        meter(result._replace(dt=2 * result.dt), [15e9])
    with pytest.raises(ValueError, match="probe count"):
        meter(result._replace(time_series=np.zeros((2, 3))), [15e9])


@pytest.mark.parametrize("group", ["_ports", "_probes"])
def test_changed_model(attached, group):
    sim, meter, result = attached
    entries = getattr(sim, group)
    entries[0] = replace(entries[0], component="ex")
    with pytest.raises(ValueError, match="ports or probes changed"):
        meter(result, [15e9])


@pytest.mark.parametrize("freqs", [[0.], [-1.], [15e9, np.nan], [np.inf], []])
def test_invalid_frequency(attached, freqs):
    _, meter, result = attached
    with pytest.raises(ValueError, match="positive and finite"):
        meter(result, freqs)
