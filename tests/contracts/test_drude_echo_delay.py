"""A quiet interval before a slow reflection cannot certify a DFT."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.core.yee import init_materials
from rfx.errors import AccuracyWarning
from rfx.measurement.echo_bound import realized_echo_bound, runner_echo_and_decay_bounds
from rfx.measurement.record_end import with_echo_bound
from rfx.ringdown._echo import forward_closing_factor


def _grid(graded=False):
    options = dict(dz_profile=np.repeat([.0009, .0011], 4)) if graded else {}
    sim = rfx.Simulation(domain=(.008,) * 3, dx=.001, boundary="pec",
                         freq_max=10e9, **options)
    grid = sim._build_realized_grid()
    return sim, grid, init_materials(grid.shape)


@pytest.mark.parametrize("graded", [False, True])
def test_only_strength_on_occupied_valid_cells_blocks_completion(graded):
    _, grid, materials = _grid(graded)
    mask = jnp.zeros(grid.shape, bool).at[1:3, 1, 1].set(True)
    valid = jnp.ones(grid.shape, bool).at[2, 1, 1].set(False)
    plan = SimpleNamespace(n_steps=100000, n_start=50000)

    @jax.jit
    def check(density):
        pole = rfx.drude_pole(2*np.pi*5e9, 0., density=density)
        bound = realized_echo_bound(grid, materials, freqs=[6e9], valid=valid,
                                    lorentz=([pole], [mask]))
        return bound, forward_closing_factor(plan, grid.dt, bound, dtype=jnp.float32)

    outside = jnp.ones(grid.shape).at[1, 1, 1].set(0.)
    background, factor = check(outside)
    assert np.isfinite(background["tau_max"]) and factor == 1.
    active, factor = check(outside.at[1, 1, 1].set(1.))
    assert np.isposinf(active["tau_max"]) and np.isnan(factor)
    assert active["n_max"] == np.nextafter(np.float32(1.), np.float32(np.inf))
    row = dict(status="pass", db=-100., window_starts={100000: (50000, 75000)},
               status_per_entry={"field": "pass", "other": "fail"})
    db, witness = with_echo_bound(-100., row, active, grid.dt)
    assert np.isnan(db) and witness["status"] == "undetermined"
    assert witness["status_per_entry"] == {"field": "undetermined", "other": "fail"}
    assert "Drude" in witness["reason"]


@pytest.mark.parametrize("graded", [False, True])
def test_only_the_stored_energy_stop_runs_without_a_finite_delay(graded):
    sim, grid, materials = _grid(graded)
    pole = rfx.drude_pole(2*np.pi*5e9, 8e6)
    for freqs, energy_stop in [((), True), ([6e9], True), ((), False), ([6e9], False)]:
        spectral, guard = runner_echo_and_decay_bounds(
            sim, grid, materials, freqs=freqs, energy_stop=energy_stop,
            lorentz=([pole], [None]))
        assert np.isposinf(spectral["tau_max"])
        if energy_stop:
            assert np.isfinite(guard["tau_max"]) and guard["tau_max"] > 0
        else:
            assert np.isposinf(guard["tau_max"])


@pytest.mark.parametrize("path", ["run", "forward", "graded"])
def test_a_port_cutoff_moved_by_its_fill_keeps_the_delay_of_a_plasma_infinite(path):
    size = (.120, .040, .020)
    options = dict(dz_profile=np.full(10, .002)) if path == "graded" else {}
    sim = rfx.Simulation(domain=size, dx=.002, freq_max=7e9, cpml_layers=8,
                         boundary=dict(x="cpml", y="pec", z="pec"), **options)
    sim.add_material("fill", eps_r=2.)
    sim.add_material("plasma", eps_r=2., lorentz_poles=[rfx.drude_pole(2*np.pi*4e9, 8e6)])
    sim.add(rfx.Box((0.,)*3, size), material="fill")
    sim.add(rfx.Box((.050, 0., 0.), (.070, .040, .020)), material="plasma")
    sim.add_waveguide_port(.020, f0=5e9, freqs=np.array([5e9]), name="in")
    run = sim.forward if path == "forward" else sim.run
    result = run(n_steps=4)
    bound = result.settling_witness["echo_bound"]
    assert bound["g"] < 1.
    assert np.isposinf(bound["tau_max"])


def _pec_response(n, h, dt, steps, frequency, plasma, damping):
    """Eliminate H and the current in each sine mode between the PECs."""
    k = np.arange(1, n)
    q = np.pi*k/n
    z = np.exp(-2j*np.pi*frequency*dt)
    a = damping*dt/2
    curl = 4*(299792458.*dt/h)**2 * np.sin(q/2)**2
    impedance = (1-z + curl*z/(1-z)
                 + (plasma*dt)**2*z/(1+a-(1-a)*z))
    projection = 2/n * np.sin(q*round(.03/h)) * np.sin(q*round(.06/h))
    t = np.arange(steps)*dt
    u = t - 48e-9
    drive = np.exp(-.5*(u/8e-9)**2)*np.cos(2*np.pi*frequency*u)
    source = dt * np.dot(drive, np.exp(-2j*np.pi*frequency*(t+dt)))
    return source * np.sum(projection/impedance)


@pytest.mark.slow
def test_fixed_record_before_the_plasma_return_cannot_pass():
    h, steps = .0015, 48954
    frequency, plasma, damping = 10e9, 2*np.pi*9.88e9, 8e6

    def pulse(t):
        u = t - 48e-9
        return jnp.exp(-.5*(u/8e-9)**2)*jnp.cos(2*np.pi*frequency*u)

    with jax.enable_x64(True):
        sim = rfx.Simulation(domain=(3., h, h), freq_max=10.3e9, dx=h,
                             boundary=dict(x="pec", y="periodic", z="periodic"),
                             precision="float64")
        sim.add_material("plasma", eps_r=1., lorentz_poles=[rfx.drude_pole(plasma, damping)])
        sim.add(rfx.Box((0.,)*3, (3., h, h)), material="plasma")
        sim.add_source((.03, 0., 0.), "ez", waveform=rfx.CustomWaveform(pulse),
                       amplitude_kind="field")
        sim.add_probe((.06, 0., 0.), "ez")
        sim.add_dft_plane_probe(axis="x", coordinate=.06, name="E", freqs=np.array([frequency]))
        with pytest.warns(AccuracyWarning, match="Drude") as notices:
            result = sim.run(n_steps=steps)
        assert all("settling_db is None" not in str(w.message) for w in notices)
        assert result.grid.shape == (2001, 1, 1)
        recorded = complex(result.dft_planes["E"].accumulator[0, 0, 0])
        dt = float(result.dt)
    reference = _pec_response(result.grid.shape[0]-1, h, dt, steps, frequency, plasma, damping)
    t = np.arange(1, steps+1)*dt
    probe = np.asarray(result.time_series[:, 0])
    direct = dt * np.dot(probe, np.exp(-2j*np.pi*frequency*t))
    np.testing.assert_allclose(recorded, direct, rtol=1e-8, atol=0.)
    assert 0 < abs(recorded) < np.inf
    assert abs(reference-recorded)/abs(recorded) > .01
    assert result.settling_witness["status"] == "undetermined"
    assert "Drude" in result.settling_witness["reason"]
    assert np.isnan(result.settling_db)
