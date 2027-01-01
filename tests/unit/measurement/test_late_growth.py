"""A probe record that grows after the drive is named; one that rings, beats or falls is not."""
from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CustomWaveform, GaussianPulse, Simulation
from rfx.core.yee import init_materials, init_state
from rfx.grid import Grid
from rfx.measurement.decay import static_remnant_advisory
from rfx.measurement.late_growth import growing_probe_poles, level_rise

DT = 2.8e-12
STEPS = np.arange(24000)


def _guide(eps):
    sim = Simulation(15e9, (.060, .018, .012), dx=1.5e-3, cpml_layers=12,
                     boundary=dict(x="cpml", y="pec", z="pec"), snap="declared")
    sim.add_material("block", eps_r=eps)
    sim.add(Box((.027, .006, .0045), (.033, .0105, .0075)), material="block")
    sim.add_source((.012, .009, .006), "ez", waveform=GaussianPulse(11e9, 1.2), amplitude_kind="current")
    sim.add_probe((.048, .009, .006), "ez")
    return sim


def _messages(sim, **length):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.run(compute_s_params=False, skip_preflight=True, **length)
    return " ".join(str(w.message) for w in caught)


@pytest.mark.parametrize("length", [
    dict(n_steps=40000), dict(num_periods=1700), dict(until_decay=1e-6, decay_max_steps=40000)],
    ids=["n_steps", "num_periods", "until_decay"])
def test_every_record_length_names_the_growth(length):
    text = _messages(_guide(2.4), **length)
    assert "Growing poles (largest growth first): 8.30" in text
    assert "A longer record carries a larger error" in text
    assert "more periods" not in text and "record stays correct" not in text
    assert "One check run with twice the record length tells them apart" in text


def test_a_growth_below_a_factor_e_says_what_can_look_the_same():
    text = _messages(_guide(2.4), n_steps=18000)
    assert "Growing poles (largest growth first): 8.30" in text
    assert "One check run with twice the record length tells them apart" in text


def test_a_growth_above_the_band_is_named():
    """A 190 mm wide metal guide used below its cutoff, with a dielectric plug: the growing field is at 687 MHz."""
    sim = Simulation(100e6, (.190, .020, .105), dx=5e-3, boundary=dict(x="pec", y="pec", z="cpml"), snap="declared")
    sim.add_material("plug", eps_r=4.4)
    sim.add(Box((0, 0, .040), (.190, .020, .065)), material="plug")
    sim.add_source((.075, .010, .045), "ey", waveform=GaussianPulse(660e6, 1.2), amplitude_kind="current")
    sim.add_probe((.115, .010, .065), "ey")
    assert "Growing poles (largest growth first): 0.687" in _messages(sim, n_steps=30000)


def test_an_empty_guide_is_not_called_growing():
    assert "Growing poles" not in _messages(_guide(1.0), n_steps=40000)


def test_a_short_record_of_a_closed_box_with_many_modes_is_not_called_growing():
    size = (.075, .0735, .006)
    sim = Simulation(15e9, size, dx=1.5e-3, boundary="pec", cpml_layers=0, snap="declared")
    sim.add_material("fill", eps_r=2.2)
    sim.add(Box((0, 0, 0), size), material="fill")
    sim.add_source((.0105, .0135, .003), "ez", waveform=GaussianPulse(8e9, .3), amplitude_kind="current")
    sim.add_probe((.0225, .0585, .003), "ez")
    assert "Growing poles" not in _messages(sim, n_steps=1550)


def test_twice_the_record_tells_two_close_steady_modes_from_growth():
    """An empty metal box whose TM modes near 5.4 GHz are closer than 1,763 steps can tell apart."""
    def box():
        sim = Simulation(15e9, (.0615, .063, .006), dx=1.5e-3, boundary="pec", cpml_layers=0, snap="declared")
        sim.add_source((.048, .0285, .003), "ez", waveform=GaussianPulse(10.356187e9, .567615))
        sim.add_probe((.024, .018, .003), "ez")
        return sim

    text = _messages(box(), n_steps=1763)
    assert "Growing poles" not in text or "One check run with twice the record length tells them apart" in text
    assert "Growing poles" not in _messages(box(), n_steps=3526)


@pytest.mark.parametrize("steps", [1400, 2000])
def test_a_cavity_that_still_fills_is_not_called_growing(steps):
    sim = Simulation(15e9, (.0405, .021, .012), dx=1.5e-3, boundary="pec", cpml_layers=0, snap="declared")
    sim.add_source((.009, .0105, .006), "ez", waveform=GaussianPulse(10.5e9, .4), amplitude_kind="current")
    sim.add_probe((.030, .0105, .006), "ez")
    sim.add(Box((.0195, 0, 0), (.021, .009, .012)), material="pec")
    sim.add(Box((.0195, .012, 0), (.021, .021, .012)), material="pec")
    assert "Growing poles" not in _messages(sim, n_steps=steps)


def _static_pulse(t):
    return jnp.exp(-((t - 1.2e-10) / 3e-11) ** 2)


@pytest.mark.parametrize("scene", [
    dict(domain=(.012, .012, .003), dx=.5e-3, boundary="cpml"),
    dict(domain=(.006, .006, .012), dx=.5e-3, boundary=dict(x="periodic", y="periodic", z="cpml")),
    dict(domain=(.012, .012, .012), dx=1e-3, boundary="cpml", dz_profile=np.full(12, 1e-3) * np.tile([.8, 1.2], 6)),
], ids=["thin slab", "periodic", "graded mesh"])
def test_a_charge_left_by_the_drive_is_still_called_static(scene):
    sim = Simulation(15e9, cpml_layers=8, snap="declared", **scene)
    place = tuple(d / 2 for d in scene["domain"])
    sim.add_source(place, "ex", waveform=CustomWaveform(_static_pulse), amplitude_kind="current")
    sim.add_probe(place, "ex")
    assert "H-share" in _messages(sim, until_decay=1e-9, decay_max_steps=2000)


def _line(f, rate=0.0, size=1.0):
    return size * np.exp(rate * STEPS) * np.sin(2 * np.pi * f * DT * STEPS)


@pytest.mark.parametrize("record,named", [
    (_line(8.3e9, 1 / 16000), True),
    (_line(8.3e9, 1 / 16000) + _line(11e9, -1 / 4000, 5.0), True),
    (_line(8.3e9), False),
    (_line(8.3e9, -1 / 16000), False),
    (_line(8.3e9) + _line(8.4e9), False),
    (_line(8e9) * np.where(STEPS > 18000, 1.5, 1.0), False),
], ids=["grows", "grows under a falling mode", "steady", "falls", "beats", "late echo"])
def test_records_of_known_poles(record, named):
    poles = growing_probe_poles(record[:, None], DT, lambda: 200, 15e9)
    assert bool(poles) is named
    if named:
        assert poles[0]["frequency_hz"] == pytest.approx(8.3e9, rel=1e-4)
        assert poles[0]["e_folding_steps"] == pytest.approx(16000, rel=1e-2)


@pytest.mark.parametrize("source_end", [200, 5900, 6100, 11900])
@pytest.mark.parametrize("e_folding", [6000, 16000, 40000])
def test_growth_is_named_wherever_the_source_ends_in_the_first_half(source_end, e_folding):
    grows = _line(8.3e9, 1 / e_folding)
    grows[:source_end] *= np.linspace(0, 1, source_end)
    poles = growing_probe_poles(grows[:, None], DT, lambda: source_end, 15e9)
    assert [round(pole["frequency_hz"] / 1e9, 2) for pole in poles] == [8.3]


@pytest.mark.parametrize("size", [3, 30, 300])
def test_growth_is_named_after_a_larger_pulse_has_passed(size):
    pulse = size * np.exp(-((STEPS - 500) / 80) ** 2) * np.sin(2 * np.pi * 9.4e9 * DT * STEPS)
    poles = growing_probe_poles((_line(8.3e9, 1 / 16000) + pulse)[:, None], DT, lambda: 200, 15e9)
    assert [round(pole["frequency_hz"] / 1e9, 2) for pole in poles] == [8.3]


@pytest.mark.parametrize("record,named", [
    (_line(8.3e9, 1 / 16000), True), (_line(8.3e9) + _line(8.4e9), False)], ids=["grows", "beats"])
@pytest.mark.parametrize("freq_max", [8.2e9, 1e9, 1e8])
def test_a_line_above_the_band_is_judged_like_one_inside(record, named, freq_max):
    poles = growing_probe_poles(record[:, None], DT, lambda: 200, freq_max)
    assert bool(poles) is named
    if named:
        assert poles[0]["frequency_hz"] == pytest.approx(8.3e9, rel=1e-4)
        assert poles[0]["e_folding_steps"] == pytest.approx(16000, rel=1e-2)


@pytest.mark.parametrize("record,read", [
    (sum(_line(f) for f in np.linspace(8.30e9, 8.33e9, 3)), 0), (_line(8.3e9, 1 / 16000), 3)], ids=["beats", "grows"])
def test_only_a_record_with_a_growing_line_is_identified(record, read, monkeypatch):
    """The full identification takes seconds; close modes that only beat upward end before it."""
    from rfx.measurement import settling

    assert level_rise(record[len(record) // 2:, None])[0] > 0
    calls, identify = [], settling.settling_db_from_named_records
    monkeypatch.setattr(settling, "settling_db_from_named_records",
                        lambda *args, **options: calls.append(1) or identify(*args, **options))
    assert bool(growing_probe_poles(record[:, None], DT, lambda: 200, 15e9)) is bool(read)
    assert len(calls) == read


def test_a_drive_in_the_last_half_leaves_the_record_unjudged():
    grows = _line(8.3e9, 1 / 16000)[:, None]
    assert growing_probe_poles(grows, DT, lambda: 13000, 15e9) == ()
    assert growing_probe_poles(grows, DT, lambda: None, 15e9) == ()


@pytest.mark.parametrize("static", [True, False], ids=["uniform field", "standing mode at zero H"])
def test_only_a_curl_free_field_is_called_static(static):
    grid = Grid(freq_max=15e9, domain=(.03, .03, .012), dx=1.5e-3, cpml_layers=0)
    state = init_state(grid.shape)
    shape = jnp.sin(jnp.pi * jnp.arange(grid.nx) / (grid.nx - 1))[:, None, None]
    state = state._replace(ez=state.ez + (1.0 if static else shape))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        static_remnant_advisory(state, init_materials(grid.shape), grid)
    assert any("H-share" in str(w.message) for w in caught) is static



@pytest.mark.parametrize("height", [.003, .012, .0003])
def test_the_curl_does_not_depend_on_the_height_of_the_cells(height):
    """A mode across x at 2.1 GHz has a curl share of 0.019 at 15 GHz, whatever the cells along z are."""
    sim = Simulation(15e9, (.072, .012, 6 * height), dx=3e-3, boundary="pec", cpml_layers=0,
                     dz_profile=np.full(6, height))
    grid = sim._build_nonuniform_grid()
    state = init_state(grid.shape)
    shape = jnp.sin(jnp.pi * jnp.arange(grid.nx) / (grid.nx - 1))[:, None, None]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        static_remnant_advisory(state._replace(ez=state.ez + shape), init_materials(grid.shape), grid)
    assert not any("H-share" in str(w.message) for w in caught)
