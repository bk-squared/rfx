"""A thinned reading of the settling check comes first; a pass needs the full windows."""
from dataclasses import replace

import numpy as np
import pytest

import rfx.sparams._tail_witness as tail_witness
from rfx.measurement.settling import settling_db_from_named_records

DT, N, FMAX = .73e-12, 3840, 14e9
FREQS = np.linspace(4e9, 14e9, 41)


def ringing(q):
    t = np.arange(N) * DT
    return (np.exp(-np.pi * 9e9 * t / q) * np.sin(2 * np.pi * 9e9 * t)).astype(np.float32)


def check(monkeypatch, q, *, refuse_thinned=False, **options):
    kept = []
    original = tail_witness._IDENTIFICATION.identify

    def observed(*args, **kwargs):
        if refuse_thinned and kwargs.get("thin"):
            raise ValueError("thinned window refused")
        model = original(*args, **kwargs)
        kept.append(model.n_decimated < model.n_window)
        return model

    monkeypatch.setattr(tail_witness, "_IDENTIFICATION",
                        replace(tail_witness._IDENTIFICATION, identify=observed))
    _, detail = settling_db_from_named_records(
        [("p", ringing(q))], dt=DT, freqs=FREQS, freq_max=FMAX, source_end_index=N // 2,
        return_detail=True, **options)
    return detail, kept


def test_a_record_still_ringing_fails_on_the_thinned_windows_alone(monkeypatch):
    detail, thinned = check(monkeypatch, 60.)
    assert detail["status"] == "fail"
    assert thinned and all(thinned)


def test_a_pass_is_judged_on_the_full_windows(monkeypatch):
    detail, thinned = check(monkeypatch, 12.)
    assert detail["status"] == "pass"
    assert thinned[0] and not thinned[-1]


@pytest.mark.parametrize("name", ["echo_bound", "closing_bound"])
def test_a_pass_the_late_echo_refuses_needs_no_full_window(monkeypatch, name):
    bound = dict(D=1., g=1., n_max=1., tau_max=N * DT, reason=None)
    detail, thinned = check(monkeypatch, 12., **{name: bound})
    assert thinned and all(thinned)
    assert detail["status"] == ("undetermined" if name == "echo_bound" else "pass")


def test_a_refused_thinned_window_leaves_the_judgement_to_the_full_one(monkeypatch):
    detail, thinned = check(monkeypatch, 60., refuse_thinned=True)
    assert detail["status"] == "fail"
    assert thinned and not any(thinned)
