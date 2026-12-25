"""One answer to when a record has ended, for every reader of it.

A reader accepts a record by its own rule: the settling verdict, the decay stop,
the default ring-down window. What it accepts must then be true: a record twice
as long gives the same answer. A record that a stored field still feeds is not
accepted. ``settling_witness`` names the frequency that it means.
"""

import warnings

import numpy as np
import pytest

import rfx
from tests._closed_box import closed_box

GRADED = np.repeat([.0009, .0011], 3)
MESHES = pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])


def run(sim, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sim.run(skip_preflight=True, **kwargs)


def port_box(graded, sigma):
    """Two lumped ports in a filled 40 x 20 x 6 mm metal box, a metal wall between them."""
    mesh = {"dz_profile": GRADED} if graded else {}
    sim = rfx.Simulation(domain=(.040, .020, .006), dx=1e-3, freq_max=10e9, boundary="pec",
                         cpml_layers=0, **mesh)
    sim.add_material("fill", eps_r=2., sigma=sigma)
    sim.add(rfx.Box((0, 0, 0), (.040, .020, .006)), material="fill")
    sim.add(rfx.Box((.024, 0, 0), (.025, .020, .0049 if graded else .005)), material="pec")
    for x in (.006, .034):
        sim.add_port((x, .009, .003), "ez", impedance=50.,
                     waveform=rfx.GaussianPulse(f0=5e9, bandwidth=.8))
    return sim


@MESHES
def test_a_settled_s_parameter_does_not_move_with_a_longer_record(graded):
    freqs = np.linspace(3e9, 7e9, 9)
    lengths = (1000, 2000, 4000, 8000)
    results = [run(port_box(graded, .04), n_steps=n, compute_s_params=True, s_param_freqs=freqs)
               for n in lengths]
    settled = [r.settling_witness["status"] == "pass" for r in results]
    assert not settled[0] and settled[-2], settled
    for shorter, longer, accepted in zip(results, results[1:], settled):
        moved = np.abs(np.asarray(shorter.s_params) - np.asarray(longer.s_params))
        if accepted:
            assert np.all(moved <= 2e-2 * np.abs(np.asarray(longer.s_params)))


def stop_of(result):
    return next(d.values for d in result.diagnostics if d.code == "until_decay.stop")


def small_box(graded, name, **material):
    sim, floor = closed_box(graded)
    sim.add_material(name, **material)
    sim.add(rfx.Box((-.001, -.001, floor), (.009, .009, floor + .008)), material=name)
    sim.add_source((.004, .004, floor + .004), "ez", amplitude_kind="current",
                   waveform=rfx.ModulatedGaussian(5.2e9, .25, 1e-9))
    sim.add_probe((.005, .004, floor + .004), "ez")
    return sim


def lossy(graded):
    return small_box(graded, "lossy", eps_r=2., sigma=.05)


def plasma(graded):
    return small_box(graded, "gas", eps_r=1., lorentz_poles=[rfx.drude_pole(2 * np.pi * 5.2e9, 0.)])


@MESHES
@pytest.mark.parametrize("scene, ends", [(lossy, True), (plasma, False)], ids=["lossy-fill", "plasma-fill"])
def test_the_decay_stop_leaves_nothing_that_comes_back(scene, ends, graded):
    """until_decay=1e-3 is 3.2 % in amplitude; no later field may reach three times that.

    The energy is read every half period of the plasma, where its electric field alone is zero time after time.
    """
    cap = 9000
    every = round(1 / (2 * 5.2e9 * float(run(scene(graded), n_steps=1).dt)))
    stop = stop_of(run(scene(graded), until_decay=1e-3, decay_max_steps=cap, decay_check_interval=every))
    accepted = stop["criterion"] != "cap"
    assert accepted == ends, stop
    if accepted:
        trace = np.abs(np.asarray(run(scene(graded), n_steps=2 * stop["stop_step"]).time_series[:, 0]))
        assert trace[stop["stop_step"]:].max() <= .1 * trace.max()


@MESHES
@pytest.mark.parametrize("bandwidth", [.7, .4, .2])
def test_resonances_do_not_depend_on_the_record_or_the_pulse(bandwidth, graded):
    """An empty 66 x 42 x 12 mm metal box: the default window reads its modes and no other line."""
    mesh = {"dz_profile": np.repeat([.0018, .0022], 3)} if graded else {}
    known = np.array([299792458. / 2 * np.hypot(m / .066, n / .042) for m in range(1, 5) for n in range(1, 4)])
    for periods in (60., 120.):
        sim = rfx.Simulation(freq_max=9e9, domain=(.066, .042, .012), dx=2e-3, boundary="pec", **mesh)
        sim.add_source((.022, .018, .006), "ez", amplitude_kind="current",
                       waveform=rfx.ModulatedGaussian(f0=6.5e9, bandwidth=bandwidth))
        sim.add_probe((.040, .012, .006), "ez")
        found = [m.freq for m in run(sim, num_periods=periods).find_resonances() if 5e9 < m.freq < 8e9]
        assert len(found) >= 2, periods
        assert max(np.min(np.abs(known / f - 1)) for f in found) < 3e-3, (periods, found)


@MESHES
def test_the_verdict_names_the_frequency_of_its_largest_error(graded):
    """The order of the frequencies, a probe and a further output's bins leave the worst one as it is."""
    up = np.linspace(3e9, 7e9, 9)
    verdicts = []
    for freqs, probe, plane in ((up, False, False), (up[::-1], False, False),
                                (up[::-1], True, False), (up[::-1], True, True)):
        sim = port_box(graded, .004)
        if probe:
            sim.add_probe((.015, .009, .003), "ez")
        if plane:
            sim.add_dft_plane_probe(axis="x", coordinate=.015, component="ez", freqs=np.array([5.25e9]))
        result = run(sim, n_steps=1500, compute_s_params=True, s_param_freqs=freqs)
        verdicts.append((None if plane else freqs, result.settling_witness))
    first = np.asarray(verdicts[0][1]["record_end_error_per_bin"], float)
    named = [v["worst_freq_hz"] for _, v in verdicts]
    np.testing.assert_allclose(named, up[first.argmax()], rtol=1e-6)
    for freqs, verdict in verdicts:
        error = np.asarray(verdict["record_end_error_per_bin"], float)
        assert verdict["freqs_hz"][error.argmax()] == verdict["worst_freq_hz"]
        if freqs is not None:
            np.testing.assert_allclose(verdict["freqs_hz"], freqs, rtol=1e-6)
