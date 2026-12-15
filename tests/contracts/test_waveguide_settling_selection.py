"""Settling follows the returned entries of a dielectric-step waveguide."""

from dataclasses import replace
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from rfx.api._spec import Result
from rfx.errors import AccuracyWarning
from rfx.measurement.declared import package_declared_measurements
from rfx.measurement.settling import attach_run_settling_witness
from rfx.measurement.waveguide_power import WaveguideCutoffWarning
from rfx.preflight.waveguide import _preflight_entry_config
from tests.oracle.test_waveguide_one_driven_column import scene


BETWEEN, ABOVE, FIELD_ONLY = np.array([5.5e9, 7.5e9, 7.8e9], np.float32).tolist()
N = 2048


def _step(mesh, drive, bins):
    sim = scene(mesh, amplitudes=tuple(float(p == drive) for p in ("p1", "p2")))
    sim._waveguide_ports = [
        replace(p, freqs=np.array(bins, np.float32)) for p in sim._waveguide_ports
    ]
    return sim


def _trace(dt, tone):
    """Three early taps cancel at the tone and dilute its tail elsewhere."""
    n = np.arange(N)
    if tone is None:
        return (n == 0).astype(float)
    omega = 2 * np.pi * tone * dt
    y = np.exp(-2.5 * n / N) * np.cos(omega * n)
    y[[0, 16, 32]] += 1e4 * np.array([1, -2 * np.cos(16 * omega), 1])
    return y


def _measure(*, drive="p2", bins=(BETWEEN, ABOVE), p1=None, p2=None,
             fields=(), probe=None, receiver_probe=None):
    sim = _step("U1", drive, bins)
    grid = sim._build_realized_grid()
    configs = []
    for entry, tone in zip(sim._waveguide_ports, (p1, p2)):
        cfg = _preflight_entry_config(sim, entry, grid=grid)
        y = _trace(float(cfg.dt), tone)
        configs.append(cfg._replace(
            v_probe_t=y, i_probe_t=y, v_ref_t=y, i_ref_t=y, n_steps_recorded=N,
            e_inc_table=np.array([1., 0.]), h_inc_table=np.zeros(1)))
    if receiver_probe is not None:
        configs[0] = configs[0]._replace(
            v_probe_t=_trace(float(configs[0].dt), receiver_probe))
    dt = float(configs[0].dt)
    series, planes = np.empty((N, 0)), None
    if fields:
        sim.add_probe((.0508, .01143, .00508), "ez")
        series = _trace(dt, probe)[:, None]
        planes = {"field": SimpleNamespace(
            axis=0, index=grid.shape[0] // 2, region=None, freqs=np.asarray(fields))}
    with warnings.catch_warnings(record=True):
        outputs = package_declared_measurements(
            sim, grid, entry="run", flux_monitors=(), waveguide_cfgs=configs)
    result = Result(state=None, time_series=series, s_params=None, freqs=None,
                    grid=grid, dt=dt, dft_planes=planes,
                    settling_echo_bound={"tau_max": .5e-9}, **outputs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = attach_run_settling_witness(sim, result, n_steps=N)
    return result, [str(w.message) for w in caught if issubclass(w.category, AccuracyWarning)]


@pytest.mark.parametrize("port", ["p1", "p2"])
def test_between_cutoffs_only_the_driven_reflection_counts(port):
    result, notices = _measure(**{port: BETWEEN})
    air, loaded = (result.waveguide_sparams[p] for p in ("p1", "p2"))
    np.testing.assert_array_equal(np.isfinite(air.s_driven), [False, True])
    assert np.isfinite(loaded.s11).all()
    row = result.settling_witness
    np.testing.assert_array_equal(row["eligible_per_bin"], [True, True])
    assert row["withheld_bins"]
    middle, upper = row["share_per_bin"]
    assert 0 < upper < .01
    if port == "p1":
        assert middle == 0 and row["status"] == "pass"
        assert row["worst_freq_hz"] == ABOVE
        assert not notices
    else:
        assert middle > .01 and row["status"] == "fail"
        assert row["worst_freq_hz"] == BETWEEN
        assert len(notices) == 1 and "S-parameters" in notices[0]


def test_passive_probe_cannot_set_the_transmission_verdict():
    result, notices = _measure(receiver_probe=ABOVE)
    assert np.isfinite(result.waveguide_sparams['p1'].s_driven[1])
    assert result.settling_witness['status'] == 'pass' and not notices
    result, notices = _measure(p1=ABOVE)
    assert result.settling_witness['status'] == 'fail'
    assert result.settling_witness['worst_freq_hz'] == ABOVE and notices


def test_zero_tail_headline_skips_unavailable_first_bin():
    result, notices = _measure(drive="p1")
    row = result.settling_witness
    np.testing.assert_array_equal(row["eligible_per_bin"], [False, True])
    np.testing.assert_array_equal(row["share_per_bin"], [0., 0.])
    assert row["status"] == "pass" and row["worst_freq_hz"] == ABOVE
    assert not notices


def test_propagating_mode_without_a_drive_cannot_supply_an_s_verdict():
    result, notices = _measure(drive=None, bins=(ABOVE,), p1=ABOVE)
    row = result.settling_witness
    np.testing.assert_array_equal(row["eligible_per_bin"], [False])
    assert row["status"] == "absent" and row["worst_freq_hz"] is None
    assert result.settling_db is None and not notices


def test_field_failure_survives_an_empty_s_selection_at_the_same_frequency():
    result, notices = _measure(drive="p1", bins=(BETWEEN,), fields=(BETWEEN,), probe=BETWEEN)
    row = result.settling_witness
    groups = {r["reads"][0]: r for r in row["runs"]}
    assert groups["S-parameters"]["status"] == "absent"
    assert groups["field-DFT planes"]["status"] == row["status"] == "fail"
    assert row["worst_freq_hz"] == BETWEEN
    assert len(notices) == 1 and "field-DFT planes" in notices[0]
    assert "S-parameters" not in notices[0]


@pytest.mark.parametrize("tone", [BETWEEN, FIELD_ONLY])
def test_port_and_field_peak_at_their_own_frequencies(tone):
    result, notices = _measure(p2=tone, fields=(BETWEEN, FIELD_ONLY), probe=FIELD_ONLY)
    groups = {r["reads"][0]: r for r in result.settling_witness["runs"]}
    port, field = groups["S-parameters"], groups["field-DFT planes"]
    np.testing.assert_array_equal(port["eligible_per_bin"], [True, True, False])
    assert port["share_per_bin"][2] == port["error_per_bin"][2] == 0
    assert field["share_per_bin"][1] == field["error_per_bin"][1] == 0
    assert field["status"] == "fail" and field["worst_freq_hz"] == FIELD_ONLY
    assert sum("field-DFT planes" in w for w in notices) == 1
    assert port["status"] == ("fail" if tone == BETWEEN else "pass")
    assert port["worst_freq_hz"] == (BETWEEN if tone == BETWEEN else ABOVE)
    assert sum("S-parameters" in w for w in notices) == int(tone == BETWEEN)


@pytest.mark.parametrize("mesh", ["U1", "G1"])
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_all_withheld_retains_cutoff_notice_without_settling_advice(mesh, entry):
    sim = _step(mesh, "p1", (BETWEEN,))
    options = {"checkpoint": False} if entry == "forward" else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = getattr(sim, entry)(n_steps=512, skip_preflight=True, **options)
        row = result.settling_witness
    assert any(issubclass(w.category, WaveguideCutoffWarning) for w in caught)
    assert not any(issubclass(w.category, AccuracyWarning) for w in caught)
    for port in result.waveguide_sparams.values():
        assert np.isnan([port.s11, port.s21, port.s_driven]).all()
    np.testing.assert_array_equal(row["eligible_per_bin"], [False])
    assert row["status"] == "absent" and row["worst_freq_hz"] is None
    assert result.settling_db is None and row["db"] is None


def test_device_and_reference_can_limit_different_bins_of_one_column():
    from rfx.measurement.waveguide_s import _paired_column_settling

    sim = _step("U1", "p2", (BETWEEN, ABOVE))
    cfgs = [_preflight_entry_config(sim, p) for p in sim._waveguide_ports]
    dt = float(cfgs[0].dt)
    quiet = _trace(dt, None)
    cfgs = [cfg._replace(
        v_ref_t=quiet, i_ref_t=quiet, v_probe_t=quiet, i_probe_t=quiet,
        n_steps_recorded=N, e_inc_table=np.array([1., 0.]), h_inc_table=np.zeros(1))
        for cfg in cfgs]
    device = [cfgs[0]._replace(v_ref_t=_trace(dt, ABOVE)), cfgs[1]]
    reference = [cfgs[0], cfgs[1]._replace(v_ref_t=_trace(dt, BETWEEN))]
    db, column = _paired_column_settling(
        device, reference, drive_index=1, device_echo_bound=None,
        reference_echo_bound=None, freq_max=sim._freq_max)
    dev, ref = column['runs']
    assert db > -40 and column['status'] == 'fail'
    assert dev['share_per_bin'][0] == 0 and ref['share_per_bin'][1] < .01
    assert (column['share_per_bin'] > .01).all()
    np.testing.assert_array_equal(column['eligible_per_port']['port0'], [False, True])


def test_normalization_growth_cannot_hide_a_delivered_failure():
    from rfx.sparams._record_selection import _combine_rows

    bins = np.array([BETWEEN, ABOVE])
    delivered = dict(status='fail', db=-20., share_per_bin=np.array([0., .1]),
                     error_per_bin=np.zeros(2), reason='')
    growth = dict(status='undetermined', db=np.nan, modal_growth_only=True,
                  share_per_bin=np.array([0., .001]), error_per_bin=np.zeros(2),
                  reason='growth below cutoff')
    for pair in ((growth, delivered), (delivered, growth)):
        report = _combine_rows(pair, bins)
        assert report['status'] == 'fail'
        assert report['worst_freq_hz'] == ABOVE
