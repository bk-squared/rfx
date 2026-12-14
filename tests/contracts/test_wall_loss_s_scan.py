"""A lossy PEC solid in CPML is admitted by the lumped/wire S scan, its loss is in S, and f0 is stated."""
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan


def frame(graded, lossy):
    kwargs = {"dz_profile": np.full(14, .002)} if graded else {}
    sim = Simulation(freq_max=12e9, domain=(.032, .040, .028), dx=.002, boundary="cpml",
                     cpml_layers=8, snap="declared", **kwargs)
    arms = (Box((.010, .008, .010), (.022, .018, .018)), Box((.010, .020, .010), (.022, .030, .018)))
    for arm in arms:
        sim.add(arm, material="pec")
        if lossy:
            sim.add_wall_loss(sigma_bulk=1e5, f0=6e9, shape=arm)
    for x in (.012, .020):
        sim.add_port((x, .018, .014), "ey", impedance=50., extent=.002)
    return sim


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_lossy_solid_s_scan(graded):
    freqs = np.linspace(3e9, 9e9, 7)
    accepted = {}
    for lossy in (False, True):
        sim = frame(graded, lossy)
        result = sim.run(n_steps=1500, compute_s_params=True, s_param_freqs=freqs)
        s = np.asarray(result.s_params)
        assert s.shape == (2, 2, len(freqs))
        accepted[lossy] = 1 - np.sum(np.abs(s) ** 2, axis=0)
        notes = [d for d in result.diagnostics if d.code == "wall_loss_band_centre_rs"]
        if not lossy:
            assert not notes
            continue
        assert len(notes) == 2
        note = notes[0]
        assert note.values["f0_hz"] == 6e9
        read = np.asarray(result.freqs, dtype=np.float64)
        assert note.values["rs_ratio_at_f_lo"] == pytest.approx(np.sqrt(6e9 / read.min()), rel=1e-12)
        assert note.values["rs_ratio_at_f_hi"] == pytest.approx(np.sqrt(6e9 / read.max()), rel=1e-12)
    assert np.all(accepted[True] > accepted[False])


def cavity(graded, extent):
    kwargs = {"dz_profile": np.full(12, .001)} if graded else {}
    sim = Simulation(freq_max=20e9, domain=(.016, .010, .012), dx=.001, boundary="pec",
                     snap="declared", **kwargs)
    wall = Box((.012, .001, .001), (.015, .009, .011))
    sim.add(wall, material="pec")
    sim.add_wall_loss(sigma_bulk=5.8e4, f0=15e9, shape=wall)
    if extent is None:
        sim.add_wall_loss(sigma_bulk=5.8e4, f0=15e9, faces=("x_lo",))
    sim.add_port((.006, .004, .006), "ey", impedance=50., extent=extent,
                 waveform=GaussianPulse(f0=15e9, bandwidth=.6))
    return sim


@pytest.mark.parametrize("extent", [None, .002], ids=["lumped", "wire"])
def test_direct_scan_matches_uniform_main_record(extent):
    freqs = np.linspace(12e9, 18e9, 13)
    steps = 600
    main = cavity(False, extent).run(n_steps=steps, compute_s_params=True, s_param_freqs=freqs)
    reference = np.asarray(main.s_params)
    peak = np.max(np.abs(reference))
    assert np.isfinite(peak) and peak > 0
    for graded in (False, True):
        scan, bins = compute_lumped_wire_s_matrix_via_scan(cavity(graded, extent), freqs, n_steps=steps)
        np.testing.assert_array_equal(bins, main.freqs)
        np.testing.assert_allclose(scan, reference, rtol=0, atol=1e-4 * peak, equal_nan=False)
