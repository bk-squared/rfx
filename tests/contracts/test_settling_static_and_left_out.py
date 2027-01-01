"""What the settling check says of a field left standing, of a probe it cannot judge, and of ports on two axes."""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from rfx import Box, CWSource, GaussianPulse, ModulatedGaussian, Simulation
from rfx.probes.settling import probe_record_settling_witness
from rfx.sparams._record_selection import build_settling_witness

DT, FREQS, STEPS = 1e-12, np.array([4e9, 6e9, 8e9]), 4000


def ring(n=STEPS, decay=150., size=1.):
    t = np.arange(n)
    return size * np.exp(-t / decay) * np.cos(2 * np.pi * 6e9 * DT * t)


def verdict(*records, components=None, n=STEPS):
    info = [(k, 2 if components is None else components[k], 0) for k in range(len(records))]
    return probe_record_settling_witness(np.stack(records, axis=1), info, source_end_index=0, dt=DT, freqs=FREQS,
                                         freq_max=8e9)


@pytest.mark.parametrize("steps", [STEPS, 2 * STEPS])
def test_a_standing_field_counts_by_its_share_of_the_endless_spectrum(steps):
    level = 5e-2
    db, detail = verdict(ring(steps) + level)
    z = np.exp(-2j * np.pi * FREQS * DT)
    recorded = np.exp(-2j * np.pi * np.outer(FREQS, np.arange(steps)) * DT) @ (ring(steps) + level)
    share = abs(level * z**steps / (1 - z)) / abs(recorded)
    assert share.max() > 1e-2
    np.testing.assert_allclose(detail["static_share_per_bin"], share, rtol=1e-3)
    assert detail["status"] == "fail" and np.isclose(db, 20 * np.log10(share.max()), atol=.1)
    assert "static field" in detail["reason"] and "longer record does not" in detail["reason"]


@pytest.mark.parametrize("level", [0., 1e-5])
def test_a_standing_field_below_one_percent_keeps_the_pass(level):
    _, detail = verdict(ring() + level)
    assert detail["status"] == "pass"


@pytest.mark.parametrize("records", [.3, 1., 2.])
def test_a_field_that_still_decays_slowly_is_counted_once_and_not_called_static(records):
    db, detail = verdict(np.exp(-np.arange(STEPS) / (records * STEPS)))
    z = np.exp(-2j * np.pi * FREQS * DT)
    pole = np.exp(-1 / (records * STEPS)) * z
    share = abs(pole**STEPS / (1 - pole**STEPS))
    assert detail["status"] == "fail" and np.isclose(db, 20 * np.log10(share.max()), atol=.5)
    assert "static field" not in (detail.get("reason") or "")


@pytest.mark.parametrize("records", [.3, 1., 10., 20.])
def test_a_slow_decay_that_misses_less_than_one_percent_passes(records):
    z = np.exp(-2j * np.pi * FREQS * DT)
    decay, pole = np.exp(-np.arange(STEPS) / (records * STEPS)), np.exp(-1 / (records * STEPS))
    kernel, tail, size = np.exp(-2j * np.pi * np.outer(FREQS, np.arange(STEPS)) * DT), (pole * z)**STEPS / (1 - pole * z), 0.
    for _ in range(60):
        size = .009 / np.max(abs(tail) / abs(kernel @ (ring() + size * decay)))
    _, detail = verdict((ring() + size * decay).astype(np.float32))
    assert detail["status"] == "pass"


def test_a_ring_and_a_standing_field_of_almost_one_percent_each_fail_together():
    z, pole = np.exp(-2j * np.pi * FREQS * DT), np.exp(-1 / (.25 * STEPS) + 2j * np.pi * 5e9 * DT)
    recorded = abs(np.exp(-2j * np.pi * np.outer(FREQS, np.arange(STEPS)) * DT) @ ring())
    tail = .5 * sum(p**STEPS / (1 - p * z) for p in (pole, pole.conjugate())) * z**STEPS
    still, level = tail * .0095 / np.max(abs(tail) / recorded), z**STEPS / (1 - z)
    level *= -.0095 / np.max(abs(level) / recorded)
    assert np.max(abs(still + level) / recorded) > .015
    sizes = [np.max(np.abs(part) / np.abs(whole)) for part, whole in ((still, tail), (level, z**STEPS / (1 - z)))]
    series = ring() + sizes[0] * np.real(pole**np.arange(STEPS)) - sizes[1]
    _, detail = verdict(series)
    assert detail["status"] == "fail" and detail["static_share_per_bin"].max() < 1e-2


NOISE = 1e-5 * np.random.default_rng(0).normal(size=STEPS)


@pytest.mark.parametrize("weak", [NOISE, ring(decay=8000., size=1e-4)])
def test_a_weak_probe_near_the_rounding_level_withdraws_the_pass_by_name(weak):
    db, detail = verdict(ring().astype(np.float32), weak.astype(np.float32))
    assert detail["status"] == "undetermined" and np.isnan(db)
    assert detail["left_out_records"] == ["probe1(ez)"]
    assert "probe1(ez) (peak " in detail["reason"] and "not told from rounding" in detail["reason"]


@pytest.mark.parametrize("s_status, plane, status", [
    ("pass", False, "pass"), ("pass", True, "undetermined"), ("fail", False, "fail"), ("fail", True, "fail")])
def test_a_weak_probe_does_not_withdraw_or_hide_the_verdict_on_s_parameters(s_status, plane, status):
    result = SimpleNamespace(time_series=np.stack([ring(), NOISE], axis=1).astype(np.float32),
                             dft_planes={"p": SimpleNamespace(freqs=FREQS)} if plane else None)
    ports = dict(status=s_status, db=-12. if s_status == "fail" else -90., reason="", share_per_bin=np.zeros(len(FREQS)),
                 error_per_bin=np.zeros(len(FREQS)), worst_freq_hz=FREQS[0])
    db, witness = build_settling_witness(
        result, bins=FREQS, dt=DT, freq_max=8e9, probe_info=[(0, 2, 0, 1, 1, 1), (1, 2, 0, 9, 9, 9)], source_end=0,
        port_source_end=0, prior_rows=[ports])
    assert witness["status"] == status and witness["runs"][1]["left_out_records"] == ["probe1(ez)"]
    assert witness["runs"][1]["status"] == ("undetermined" if plane else "pass")
    assert db == -12. if status == "fail" else np.isnan(db) == (status == "undetermined")
    assert ("probe1(ez)" in witness["reason"]) == (status == "undetermined")


def test_a_component_zero_by_symmetry_keeps_the_pass_where_its_cell_is_recorded():
    series = np.stack([ring(), NOISE, ring()], axis=1).astype(np.float32)
    options = dict(source_end_index=0, dt=DT, freqs=FREQS, freq_max=8e9)
    _, lone = probe_record_settling_witness(series[:, :2], [(0, 2, 0, 1, 1, 1), (1, 2, 0, 9, 9, 9)], **options)
    _, seen = probe_record_settling_witness(series, [(0, 2, 0, 1, 1, 1), (1, 2, 0, 9, 9, 9), (2, 0, 0, 9, 9, 9)], **options)
    assert lone["status"] == "undetermined" and seen["status"] == "pass"
    assert [row["name"] for row in seen["skipped_records"]] == ["probe1(ez)"]


def test_a_strong_probe_does_not_hide_a_cavity_that_still_rings_behind_a_slot():
    sim = Simulation(freq_max=18e9, domain=(.04, .02, .02), dx=1e-3, boundary="cpml", cpml_layers=10)
    sim.add_material("lossy", eps_r=3., sigma=.02)
    for lo, hi in (((.016, .002, .002), (.019, .009, .018)), ((.016, .012, .002), (.019, .018, .018)),
                   ((.016, .009, .002), (.019, .012, .010)), ((.016, .009, .011), (.019, .012, .018)),
                   ((.033, .002, .002), (.036, .018, .018)),
                   ((.016, .002, .002), (.036, .005, .018)), ((.016, .015, .002), (.036, .018, .018)),
                   ((.016, .002, .002), (.036, .018, .005)), ((.016, .002, .015), (.036, .018, .018))):
        sim.add(Box(lo, hi), material="pec")
    sim.add(Box((.028, .006, .006), (.032, .014, .014)), material="lossy")
    sim.add_source((.006, .01, .01), "ez", waveform=GaussianPulse(f0=13e9, bandwidth=1.), amplitude_kind="current")
    for x in (.010, .024):
        sim.add_probe((x, .01, .01), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=.024, component="ez", freqs=np.linspace(9e9, 17e9, 17), name="inside")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        witness = sim.run(n_steps=3000).settling_witness
    assert witness["status"] == "undetermined" and "probe1(ez) (peak " in witness["reason"]
    assert any("probe1(ez)" in str(w.message) for w in caught)


def test_a_weak_probe_that_still_rings_withdraws_the_pass_by_name():
    db, detail = verdict(ring(), ring(decay=8000., size=1e-5))
    assert detail["status"] == "undetermined" and np.isnan(db)
    assert detail["left_out_records"] == ["probe1(ez)"] and "probe1(ez) (alone: " in detail["reason"]
    assert verdict(ring(decay=8000., size=1e-5))[1]["status"] != "pass"


def test_a_weak_probe_that_is_settled_keeps_the_pass():
    _, detail = verdict(ring(), ring(size=1e-3))
    assert detail["status"] == "pass" and detail["left_out_records"] == ["probe1(ez)"]


@pytest.mark.parametrize("waveform, probe, status, warned", [
    (GaussianPulse(f0=3e9, bandwidth=.8), .08, "pass", False), (ModulatedGaussian(f0=3e9, bandwidth=.35), .08, "pass", False),
    (ModulatedGaussian(f0=3e9, bandwidth=.42), .08, "pass", True), (ModulatedGaussian(f0=3e9, bandwidth=.42), .018, "fail", True),
    (CWSource(f0=3e9), .08, "undetermined", False)])
def test_the_static_field_of_a_pulse_fails_at_a_near_probe_and_is_named_for_a_plane_no_probe_sees(waveform, probe, status, warned):
    sim = Simulation(freq_max=6e9, domain=(.09, .06, .06), dx=.002, boundary="cpml", cpml_layers=8)
    sim.add_source((.014, .03, .03), "ez", waveform=waveform, amplitude_kind="current")
    sim.add_probe((probe, .03, .03), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=.018, component="ez", freqs=np.array([1.5e9, 3e9, 4.5e9]), name="near")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        witness = sim.run(n_steps=1500).settling_witness
    said = [str(w.message) for w in caught if "static field" in str(w.message)]
    assert witness["status"] == status and len(said) == warned
    if warned:
        assert "GaussianPulse" in said[0] and "Increase n_steps" not in said[0]
        assert ("DFT planes" in said[0] and "0.0276" in said[0]) if status == "pass" else "probe0(ez)" in said[0]


def test_a_ring_on_a_plane_is_not_called_a_static_field():
    sim = Simulation(freq_max=8e9, domain=(.05, .04, .03), dx=.0025, boundary="pec")
    sim.add_material("lossy air", eps_r=1., sigma=.005)
    sim.add(Box((0, 0, 0), (.05, .04, .03)), material="lossy air")
    sim.add_source((.015, .015, .015), "ez", waveform=ModulatedGaussian(f0=3e9, bandwidth=.5), amplitude_kind="current")
    sim.add_probe((.0175, .015, .015), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=.035, component="ez", freqs=np.array([1.5e9, 2e9]), name="far")
    short, long = (sim.run(n_steps=n) for n in (4600, 16000))
    planes = [np.asarray(r.dft_planes["far"].accumulator) for r in (short, long)]
    off = np.sqrt(np.sum(abs(planes[0] - planes[1])**2, axis=(1, 2)) / np.sum(abs(planes[1])**2, axis=(1, 2)))
    assert off.max() < .01
    assert short.settling_witness["status"] == "pass"


def tee():
    sim = Simulation(freq_max=10e9, domain=(.12, .12, .02), dx=.002, cpml_layers=10,
                     boundary={"x": "cpml", "y": "cpml", "z": "pec"})
    for lo, hi in (((0, 0, 0), (.12, .04, .02)), ((0, .08, 0), (.04, .12, .02)), ((.08, .08, 0), (.12, .12, .02))):
        sim.add(Box(lo, hi), material="pec")
    freqs = np.linspace(4.5e9, 7e9, 4)
    for at, direction, y, name in ((.01, "+x", (.04, .08), "left"), (.11, "-x", (.04, .08), "right")):
        sim.add_waveguide_port(at, direction=direction, y_range=y, z_range=(0, .02), freqs=freqs, f0=6e9, name=name)
    sim.add_waveguide_port(.11, direction="-y", x_range=(.04, .08), z_range=(0, .02), freqs=freqs, f0=6e9, name="top")
    return sim


def test_a_junction_with_ports_on_two_axes_is_judged_and_the_message_names_the_given_steps():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = tee().compute_waveguide_s_matrix(n_steps=2000, normalize=False)
    said = [str(w.message) for w in caught if "settling witness" in str(w.message)]
    assert np.all(np.isfinite(np.asarray(result.settling_db))[:2]) and "source end is unavailable" not in said[0]
    assert "Increase n_steps" in said[0] and "Increase num_periods" not in said[0]
