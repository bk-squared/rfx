"""In a closed domain the energy stop must follow the reactive state at field zeros."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.core.yee import EPS_0
from rfx.measurement.decay import DecayStop
from rfx.measurement.reactive_energy import circuit_energy, pole_energy
from tests._closed_box import closed_box


def _stop(result):
    return next(d.values for d in result.diagnostics if d.code == "until_decay.stop")


@pytest.mark.slow
@pytest.mark.parametrize("graded", [False, True])
def test_plasma_oscillation_survives_electric_zeros(graded):
    sim, floor = closed_box(graded)
    sim.add_material("gas", eps_r=1., lorentz_poles=[rfx.drude_pole(2*np.pi*5.2e9, 0.)])
    sim.add(rfx.Box((-.001, -.001, floor), (.009, .009, floor + .008)), material="gas")
    sim.add_source((.004, .004, floor + .004), "ez", amplitude_kind="current",
                   waveform=rfx.ModulatedGaussian(5.2e9, .25, 1e-9))
    sim.add_probe((.005, .004, floor + .004), "ez")
    result = sim.run(until_decay=.001, decay_max_steps=9000, decay_check_interval=50)
    record = _stop(result)
    assert record["criterion"] == "cap" and record["stop_step"] == 9000
    assert record["reached"] > .99
    trace = np.abs(np.asarray(result.time_series[:, 0]))
    assert np.max(trace[5900:]) > .99 * np.max(trace[3000:5900]) > 0


def _line(graded):
    """The field points along the line and is uniform across it, so it has no curl and an absorber takes nothing.
    A graded run() accepts until_decay only with an absorber."""
    mesh = {"dz_profile": np.array([.001])} if graded else {}
    return rfx.Simulation(freq_max=10e9, dx=.001, domain=(.012, .001, .001),
                          boundary=dict(x="cpml" if graded else "pec", y="periodic", z="periodic"),
                          precision="float64", **mesh)


GAP = (.006, 0., 0.)
L = 18e-9
C = 1e-12
OMEGA = 2 * np.pi * 5.2e9
GAMMA = 2e9
R = 400.


@pytest.mark.parametrize("graded", [False, True])
def test_parallel_lc_at_every_step(graded):
    with jax.enable_x64(True):
        sim = _line(graded)
        pulse = rfx.CustomWaveform(lambda t: 1e-9 * jnp.where(
            t < .9e-12, 1., jnp.where(t < 2.8e-12, -1., 0.)))
        sim.add_source(GAP, "ex", amplitude_kind="current", waveform=pulse)
        sim.add_lumped_rlc(GAP, "ex", L=L, C=C, topology="parallel")
        sim.add_probe(GAP, "ex")
        result = sim.run(until_decay=.001, decay_check_interval=1, decay_max_steps=850)
    assert result.grid.shape[1:] == (1, 1)
    record = _stop(result)
    assert record["criterion"] == "cap" and record["stop_step"] == 850
    assert record["reached"] == pytest.approx(1., rel=2e-6)
    trace = np.abs(np.asarray(result.time_series[:, 0]))
    first = np.max(trace[record["drive_end_step"]:223])
    assert np.max(trace[223:]) > .99 * first > 0


def _drude_balance(dt, steps):
    """Use the two free roots of the E recurrence and subtract collisional heat."""
    g = GAMMA * dt / 2
    k = (OMEGA * dt)**2
    roots = np.roots([1 + g, k - 2, 1 - g])
    weights = np.linalg.solve([np.ones(2), roots], [1., 1 - k / (1 + g)])
    e = np.real(weights @ roots[:, None]**np.arange(steps))
    loss = (g / k) * (np.r_[1., e[:-2]] - e[1:])**2
    return np.r_[1., 1 - np.cumsum(loss)]


def _rlc_balance(dt, steps):
    """One periodic transverse cell has zero curl and a parallel vacuum capacitance.

    The element is solved with its edge's own drive in the same step, so the kick passes the trapezoidal solve.
    """
    capacitance = C + EPS_0 * .001
    generator = np.array([[-1 / (R * capacitance), -1 / capacitance], [1 / L, 0.]])
    half = dt / 2 * generator
    advance = np.linalg.solve(np.eye(2) - half, np.eye(2) + half)
    state = np.linalg.solve(np.eye(2) - half, [1., 0.])
    energy = []
    for _ in range(steps):
        v, i = state
        energy.append(capacitance * v**2 + L * i**2)
        state = advance @ state
    return np.array(energy)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("model", ["drude", "rlc"])
def test_lossy_stop_matches_stored_energy(model, graded, monkeypatch):
    observed = []
    check = DecayStop.check

    def capture(rule, count, energy):
        answer = check(rule, count, energy)
        if rule.last is not None:
            observed.append(rule.last[:3])
        return answer

    monkeypatch.setattr(DecayStop, "check", capture)
    cap, interval, threshold = 1500, 5, .2
    with jax.enable_x64(True):
        sim = _line(graded)
        if model == "drude":
            sim.add_material("gas", eps_r=1., lorentz_poles=[rfx.drude_pole(OMEGA, GAMMA)])
            sim.add(rfx.Box((-.001,) * 3, (.013, .002, .002)), material="gas")
            balance = _drude_balance
        else:
            sim.add_lumped_rlc(GAP, "ex", R=R, L=L, C=C, topology="parallel")
            balance = _rlc_balance
        pulse = rfx.CustomWaveform(lambda t: jnp.where(t < .9e-12, 1e-9, 0.))
        sim.add_source(GAP, "ex", amplitude_kind="current", waveform=pulse)
        sim.add_probe(GAP, "ex")
        result = sim.run(until_decay=threshold, decay_check_interval=interval, decay_max_steps=cap)
    assert result.grid.shape[1:] == (1, 1)
    record = _stop(result)
    assert record["drive_end_step"] <= interval
    counts = np.arange(interval, cap + 1, interval)
    energy = balance(float(result.dt), cap)[counts - 1]
    ratio = energy / np.maximum.accumulate(energy)
    below = ratio < threshold
    eligible = counts[1:] >= max(100, record["echo_ready_step"])
    last = 1 + np.flatnonzero(below[:-1] & below[1:] & eligible)[0]
    assert record["criterion"] == "threshold" and record["stop_step"] == counts[last]
    steps, measured, reference = np.asarray(observed).T
    np.testing.assert_array_equal(steps, counts[:last + 1])
    np.testing.assert_allclose(measured / reference, ratio[:last + 1], rtol=2e-6)
    assert record["reached"] == pytest.approx(ratio[last], rel=2e-6)


def test_series_charge_and_current_share_no_folded_capacitance():
    region = (slice(1, 3),) * 3
    meta = dict(i=1, j=1, k=1, component="ey", has_inductor=True, has_capacitor=True,
                is_series=True, dt=2e-12, dx=.002, dt_dx_over_L=2e-12*.002/L,
                dt_over_C_dx=2e-12/.002/C)
    series = SimpleNamespace(**meta)
    folded = SimpleNamespace(**{**meta, "is_series": False})
    pad = SimpleNamespace(**{**meta, "j": 0})
    state = SimpleNamespace(inductor_current=3e-3, capacitor_charge=2e-13)
    w = circuit_energy((state,) * 3, (series, folded, pad), region, (0, 1, 2))
    expected = 2 * L * (3e-3)**2 + (2e-13)**2 / C
    assert float(w) * EPS_0 == pytest.approx(expected, rel=1e-6, abs=0)


def test_pole_storage_uses_electric_volumes_and_real_complex_work():
    with jax.enable_x64(True):
        shape = (1, 3, 1, 1)
        region = (slice(1, 3), slice(0, 1), slice(0, 1))
        p = jnp.array([8., 2j, 0.]).reshape(shape)
        v = jnp.array([5., 1 + 1j, 0.]).reshape(shape)
        e = jnp.array([7., 2 - 3j, 0.]).reshape(shape[1:])
        c = jnp.array([1., .2, 0.]).reshape(shape) * EPS_0
        r = jnp.full(shape, .3)
        d = jnp.full(shape, .1)
        carry = dict(fdtd=SimpleNamespace(ez=e),
                     debye=SimpleNamespace(pz=p * EPS_0, box=None),
                     lorentz=SimpleNamespace(pz=p * EPS_0, vz=v * EPS_0, box=None))
        debye = SimpleNamespace(relax=1 - r, beta=(None, None, c))
        lorentz = SimpleNamespace(damping=(None, None, d), restoring=r, c=(None, None, c))
        dv = jnp.array([3., 4.]).reshape(2, 1, 1)
        w = pole_energy(carry, debye, lorentz, region, ((None, None, dv), None), (2,))
    expected = 3 * ((.95 * 2 + .3 * 2) / .2 - 1 + .7 * 4 / .4)
    assert float(w) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("kind", ["debye", "lorentz"])
def test_poles_held_on_a_box_store_the_same_energy(kind):
    """A block away from the corner of the grid: coefficients on its box and on the whole grid give one energy."""
    from rfx.grid import Grid
    from rfx.materials.debye import DebyePole, init_debye
    from rfx.materials.lorentz import init_lorentz, lorentz_pole
    from rfx.model.dispersive_poles import on_whole_grid
    from rfx.model.materials import with_components
    from rfx.core.yee import init_materials

    grid = Grid(freq_max=10e9, domain=(.012, .010, .008), dx=1e-3, cpml_layers=0)
    mask = np.zeros(grid.shape, bool)
    mask[6:9, 5:8, 3:6] = True
    pole, init = ((DebyePole(3., 1e-11), init_debye) if kind == "debye" else
                  (lorentz_pole(1.5, 4e10, 1e9), init_lorentz))
    materials = with_components(init_materials(grid.shape), grid, periodic=(False,) * 3, high_wall=(False,) * 3,
                                **{kind + "_spec": ([pole], [jnp.asarray(mask)])})
    coeffs, state = init([pole], materials, grid.dt, mask=[jnp.asarray(mask)])
    assert coeffs.box == state.box and min(lo for lo, _ in state.box.bounds) > 0
    rng = np.random.default_rng(0)
    strength = coeffs.beta if kind == "debye" else coeffs.c
    state = state._replace(**{name: jnp.asarray(1e-12 * rng.normal(size=state.box.shape), jnp.float32)[None]
                              * (strength["xyz".index(name[1])] > 0) for name in state._fields if name != "box"})
    fields = SimpleNamespace(**{"e" + a: jnp.asarray(rng.normal(size=grid.shape), jnp.float32) for a in "xyz"})

    def stored(terms, region):
        pair = (terms, None) if kind == "debye" else (None, terms)
        return float(pole_energy({kind: state, "fdtd": fields}, *pair, region, 1., (0, 1, 2)))

    whole = tuple(slice(0, n) for n in grid.shape)
    for region in (whole, (slice(7, 9), slice(0, 7), slice(4, 9))):
        value = stored(coeffs, region)
        assert np.isfinite(value) and value != 0
        assert value == stored(on_whole_grid(coeffs, grid.shape), region)


def test_a_dispersive_block_away_from_the_corner_runs_until_decay():
    sim = rfx.Simulation(freq_max=12e9, dx=.001, domain=(.014,) * 3, boundary="pec")
    sim.add_material("loss", eps_r=2., debye_poles=[rfx.DebyePole(4., 2e-11)])
    sim.add(rfx.Box((.006,) * 3, (.010,) * 3), material="loss")
    sim.add_source((.004, .005, .005), "ez", waveform=rfx.GaussianPulse(f0=8e9, bandwidth=.8), amplitude_kind="current")
    sim.add_probe((.008, .008, .008), "ez")
    result = sim.run(until_decay=.5, decay_max_steps=3000, skip_preflight=True)
    assert _stop(result)["criterion"] != "cap"
