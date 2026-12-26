"""A slow line beyond the identification band can still reach read bins."""

from dataclasses import replace

import numpy as np
import pytest

from rfx.sparams import _tail_witness as witness


@pytest.mark.parametrize("sign,stored", [(-1, True), (1, True), (1, False)])
def test_folded_slow_line_cannot_pass(monkeypatch, sign, stored):
    if not stored:
        base = witness._IDENTIFICATION

        def poles_only(*args, **kwargs):
            return replace(base.identify(*args, **kwargs), coefficient_record=None)

        monkeypatch.setattr(witness, "_IDENTIFICATION", replace(base, identify=poles_only))

    dt = 5.719724608593016e-13
    n = 17484
    bins = np.array([6., 7.15, 10.]) * 1e9
    pole = -np.pi * 32.5e9 / 1300 + sign * 2j * np.pi * 32.5e9
    t = np.arange(n) * dt
    y = np.exp(pole * t)
    step = (pole - 2j * np.pi * bins) * dt
    omitted = dt * np.exp(step * n) / -np.expm1(step)
    recorded = dt * (np.exp(-2j * np.pi * np.outer(bins, t)) @ y)
    exact = abs(omitted / recorded)
    assert np.all(exact > .01)
    result = witness.tail_share_witness([("probe", y)], dt, 0, bins, freq_max=11e9)
    assert result.status == "fail"
    np.testing.assert_allclose(result.share_per_bin, exact, rtol=1e-6)


def test_refused_wider_fit_withholds_reader_pass(monkeypatch):
    dt = 5.719724608593016e-13
    t = np.arange(17484) * dt
    y = np.exp((-np.pi * 32.5e9 / 1300 + 2j * np.pi * 32.5e9) * t)
    base = witness._IDENTIFICATION

    def limited(*args, freq_max, **kwargs):
        if freq_max > 11e9:
            raise ValueError("wider fit over memory budget")
        return base.identify(*args, freq_max=freq_max, **kwargs)

    monkeypatch.setattr(witness, "_IDENTIFICATION", replace(base, identify=limited))
    result = witness.tail_share_witness(
        [("v", y), ("ref", 1000 * y)], dt, 0, [7.15e9], freq_max=11e9,
        scale_groups={"v": "V", "ref": "V"},
        reader={"sampling": {}, "entries": {"ratio": ({"v": 1.}, {"ref": 1.})}})
    assert result.status_per_entry == {"ratio": "undetermined"}
    assert np.isnan(result.db)
    assert "wider fit over memory budget" in result.reason


@pytest.fixture
def limited_reader(monkeypatch):
    base = witness._IDENTIFICATION
    dt = 5.719724608593016e-13
    t = np.arange(17484) * dt

    def tone(ghz, quality):
        return np.exp(np.pi * ghz * 1e9 * (-1 / quality + 2j) * t)

    def limited(*args, freq_max, **kwargs):
        if freq_max > 50e9:
            raise ValueError("wider fit over memory budget")
        return base.identify(*args, freq_max=freq_max, **kwargs)

    monkeypatch.setattr(witness, "_IDENTIFICATION", replace(base, identify=limited))

    def read(v, ref, *, isolated=False, unused=None):
        records = [("v", v), ("ref", ref)]
        entries = {"S21": ({"v": 1.}, {"ref": 1.}), "S22": ({"ref": 1.}, {"ref": 1.})}
        if isolated:
            records.append(("iso", np.zeros_like(t)))
            entries["S11"] = ({"iso": 1.}, {"ref": 1.})
        if unused is not None:
            records.append(("unused", unused))
            entries["S21"][0]["unused"] = 0.
        db = {}
        result = witness.tail_share_witness(
            records, dt, 0, [7.15e9], freq_max=11e9, _record_results=db,
            reader={"sampling": {}, "entries": entries})
        return result, db

    return read, tone


def test_isolated_port_does_not_invalidate_clean_retry(limited_reader):
    read, tone = limited_reader
    ref = tone(8, 30)
    result, db = read(.002 * ref + .005 * tone(32.5, 1300), ref, isolated=True)
    assert result.status_per_entry == {"S11": "undetermined", "S21": "fail", "S22": "pass"}
    assert np.isfinite(db["ref"])
    assert "full-rate residual" not in result.reason


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reference_noise_and_unused_channels_fit_within_budget(limited_reader, dtype):
    read, tone = limited_reader
    fast = tone(8, 30)
    result, _ = read(.002 * fast + .005 * tone(32.5, 1300), fast.real.astype(dtype),
                     unused=tone(400, 100000))
    assert result.status_per_entry == {"S21": "fail", "S22": "pass"}


def test_remaining_residual_only_withholds_affected_ratio(limited_reader):
    read, tone = limited_reader
    ref = tone(8, 30)
    result, db = read(.012 * ref + .005 * tone(32.5, 1300) + .009 * tone(150, 20000), ref)
    assert result.status_per_entry == {"S21": "undetermined", "S22": "pass"}
    assert result.status == "undetermined" and np.isnan(result.db)
    assert np.isfinite(db["ref"]) and np.isnan(db["v"])
    assert "full-rate residual" in result.reason


def test_a_refused_wider_fit_only_withholds_the_entry_that_needs_it(limited_reader):
    read, tone = limited_reader
    ref = tone(8, 30)
    clean, clean_db = read(.002 * ref, ref)
    result, db = read(.002 * ref + .005 * tone(400, 16000), ref)
    assert clean.status_per_entry == {"S21": "pass", "S22": "pass"}
    assert result.status_per_entry == {"S21": "undetermined", "S22": "pass"}
    assert result.status == "undetermined" and np.isnan(result.db)
    np.testing.assert_allclose(result.record_end_error_per_entry["S22"],
                               clean.record_end_error_per_entry["S22"], atol=1e-6)
    assert np.isnan(db["v"]) and db["ref"] == pytest.approx(clean_db["ref"], abs=1e-3)
    assert "wider fit over memory budget" in result.reason and "for S21" in result.reason


def test_retry_targets_largest_tail_contribution(limited_reader):
    read, tone = limited_reader
    ref = tone(8, 30)
    result, _ = read(.002 * ref + .005 * tone(24, 1300) + .006 * tone(400, 100000), ref)
    assert result.status_per_entry == {"S21": "fail", "S22": "pass"}
