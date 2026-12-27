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


def lossy_plasma(graded):
    sim = small_box(graded, "gas", eps_r=1., lorentz_poles=[rfx.drude_pole(2 * np.pi * 5.2e9, 2 * np.pi * .3e9)])
    sim.add_dft_plane_probe(axis="x", coordinate=.005, component="ez", freqs=np.linspace(4e9, 9e9, 6), name="cut")
    return sim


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
def test_the_decay_stop_of_a_lossy_plasma_gives_the_spectrum_of_a_longer_record(graded):
    """The stop runs and its spectrum holds, though the settling verdict has no finite delay to pass it with."""
    stopped = run(lossy_plasma(graded), until_decay=1e-6, decay_max_steps=30000)
    stop = stop_of(stopped)
    assert stop["criterion"] == "threshold", stop
    assert stopped.settling_witness["status"] != "pass"
    longer = run(lossy_plasma(graded), n_steps=2 * stop["stop_step"])
    a, b = (np.asarray(r.dft_planes["cut"].accumulator) for r in (stopped, longer))
    assert np.abs(a - b).max() <= 1e-2 * np.abs(b).max()


FACES = ((.004,) * 3, (.020,) * 3)


def dielectric_resonator(graded):
    """A ceramic cube of 8 mm that rings in open space."""
    mesh = {"dz_profile": np.repeat([.0009, .0011, .0009, .0011], 6)} if graded else {}
    sim = rfx.Simulation(domain=(.024,) * 3, dx=1e-3, freq_max=10e9, boundary="cpml", cpml_layers=8, **mesh)
    sim.add_material("ceramic", eps_r=20.)
    sim.add(rfx.Box((.008,) * 3, (.016,) * 3), material="ceramic")
    sim.add_source((.010, .012, .012), "ez", amplitude_kind="current",
                   waveform=rfx.GaussianPulse(f0=6e9, bandwidth=.8))
    sim.add_probe((.014, .012, .012), "ez")
    return sim


@MESHES
def test_the_radiated_power_stop_does_not_depend_on_when_it_reads(graded):
    """The power of the ring is zero every 26 steps, so readings 50 or 52 steps apart can all miss it."""
    common = dict(until_decay=1e-4, radiated_flux_box=FACES, decay_min_steps=100, decay_max_steps=8000)
    every_step = stop_of(run(dielectric_resonator(graded), decay_check_interval=1, decay_energy_consecutive=60, **common))
    sparse = stop_of(run(dielectric_resonator(graded), decay_check_interval=52 if graded else 50, **common))
    assert every_step["criterion"] == sparse["criterion"] == "threshold"
    assert sparse["stop_step"] >= .95 * every_step["stop_step"], (sparse, every_step)


@MESHES
def test_a_settled_far_field_does_not_move_with_a_longer_record(graded):
    fields, settled = [], []
    for n in (1000, 8000, 16000):
        sim = dielectric_resonator(graded)
        sim.add_ntff_box(*FACES, freqs=np.array([5e9, 6.5e9, 8e9]))
        result = run(sim, n_steps=n)
        settled.append(result.settling_witness["status"] == "pass")
        far = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid,
                                    np.linspace(.2, 2.9, 7), np.array([0., 1.2]))
        fields.append(np.stack([np.asarray(far.E_theta), np.asarray(far.E_phi)], axis=1).reshape(3, -1))
    assert settled[:2] == [False, True], settled
    peak = np.abs(fields[2]).max(axis=1)
    assert np.all(np.abs(fields[1] - fields[2]).max(axis=1) <= 1e-2 * peak)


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
