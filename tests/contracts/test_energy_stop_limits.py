"""What ``until_decay`` does not judge, and what a run says then."""

import warnings

import numpy as np
import pytest

import rfx


def run(sim, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim.run(skip_preflight=True, **kwargs)
    return result, [str(w.message) for w in caught]


def two_rooms(probe):
    """A lossy room with the source and a narrow opening to a second room that rings on."""
    sim = rfx.Simulation(domain=(.040, .020, .001), dx=1e-3, freq_max=10e9, boundary="pec",
                         cpml_layers=0, mode="2d_tmz")
    for name, x, sigma in (("lossy", 0., .1), ("quiet", .021, .004)):
        sim.add_material(name, eps_r=2., sigma=sigma)
        sim.add(rfx.Box((x, 0, 0), (x + .020, .020, .001)), material=name)
    for y in ((0, .008), (.012, .020)):
        sim.add(rfx.Box((.020, y[0], 0), (.021, y[1], .001)), material="pec")
    sim.add_source((.008, .009, 0), "ez", amplitude_kind="current",
                   waveform=rfx.GaussianPulse(f0=8e9, bandwidth=.8))
    if probe:
        sim.add_probe((.030, .011, 0), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=.030, component="ez", freqs=np.linspace(6e9, 10e9, 9), name="cut")
    return sim


@pytest.mark.parametrize("probe, words", [(True, "settling witness NOT PASSED"), (False, "no ring-down settling witness")])
def test_a_weakly_fed_room_that_still_rings_is_named(probe, words):
    """The threshold is a share of the whole energy, so the run can end while the second room rings; it says so."""
    ended, said = run(two_rooms(probe), until_decay=1e-3, decay_max_steps=20000)
    whole, _ = run(two_rooms(probe), n_steps=20000)
    a, b = (np.asarray(r.dft_planes["cut"].accumulator) for r in (ended, whole))
    assert np.abs(a - b).max() > .1 * np.abs(b).max()
    assert ended.settling_witness["status"] != "pass"
    assert any(words in line for line in said), said


def test_an_empty_plane_wave_run_ends_late_with_the_right_flux():
    """The reference of the stop is what the pulse leaves behind, so the run goes on and its flux does not move."""
    def scene():
        sim = rfx.Simulation(domain=(.060, .008, .001), dx=1e-3, freq_max=16e9, boundary="cpml",
                             cpml_layers=10, mode="2d_tmz")
        sim.add_tfsf_source(f0=9e9, bandwidth=.9, polarization="ez", direction="+x")
        sim.add_flux_monitor(axis="x", coordinate=.040, freqs=np.linspace(4e9, 14e9, 11), name="on")
        return sim

    ended, _ = run(scene(), until_decay=1e-3, decay_max_steps=8000)
    stop = next(d.values for d in ended.diagnostics if d.code == "until_decay.stop")
    fixed, _ = run(scene(), n_steps=1500)
    a, b = (np.asarray(rfx.flux_spectrum(r.flux_monitors["on"])) for r in (ended, fixed))
    assert stop["stop_step"] > 1500
    np.testing.assert_allclose(a, b, rtol=1e-3)
