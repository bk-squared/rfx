"""compute_rcs says for which frequencies its record was too short, and never changes a value for it."""
import re
import warnings

import numpy as np
import pytest

from rfx.core.yee import init_materials
from rfx.errors import AccuracyWarning
from rfx.grid import Grid
from rfx.measurement.rcs import compute_rcs
from rfx.measurement.record_end import holds_echoes, steps_that_hold_echoes

FREQS = np.array([5e9, 6e9, 7e9])


def _named_in(message, freqs):
    """The requested frequencies that a warning names, by itself or inside a range."""
    ends = [(float(a), float(b or a)) for text in re.findall(r"at ([\d., to]+) GHz the", message)
            for a, b in re.findall(r"([\d.]+)(?: to ([\d.]+))?", text)]
    gap = min(1e-6, *np.diff(np.sort(freqs))/2e9)
    return [f for f in freqs if any(a - gap <= f/1e9 <= b + gap for a, b in ends)]


def _backscatter(n_steps, *, eps=1., sigma=0., **options):
    grid = Grid(freq_max=10e9, domain=(.024,)*3, dx=.002, cpml_layers=6)
    cells = (slice(10, 15),)*3
    m = init_materials(grid.shape)
    m = m._replace(eps_r=m.eps_r.at[cells].set(eps), sigma=m.sigma.at[cells].set(sigma))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = compute_rcs(grid, m, n_steps, f0=5e9, bandwidth=.8, cpml_layers=6, freqs=FREQS,
                             theta_obs=np.array([np.pi/2]), phi_obs=np.array([np.pi]), **options)
    return getattr(result, "rcs", result), [str(w.message) for w in caught
                    if issubclass(w.category, AccuracyWarning) and "monostatic_rcs" in str(w.message)]


def test_a_ringing_target_is_named_until_its_record_is_long_enough():
    short, said = _backscatter(600, eps=30.)
    shortest = short.settling_witness["shortest_judged_steps"]
    assert short.settling_witness["status"] == "undetermined"
    assert len(said) == 1 and _named_in(said[0], FREQS) == FREQS.tolist() and f"n_steps={shortest} " in said[0]

    judged, said = _backscatter(shortest, eps=30.)
    reference, _ = _backscatter(8*shortest, eps=30.)
    witness = judged.settling_witness
    assert witness["shortest_judged_steps"] is None and witness["freqs_hz"] == FREQS.tolist()
    off = abs(judged.monostatic_rcs - reference.monostatic_rcs) > .09
    accepted = np.array(witness["status_per_frequency"]) == "pass"
    assert off.any() and not (off & accepted).any()
    assert set(FREQS[off]) <= set(_named_in(said[0], FREQS))


def test_a_settled_metal_target_passes_without_a_warning():
    result, said = _backscatter(1500, sigma=1e7)
    assert result.settling_witness["status"] == "pass" and result.settling_db <= -40
    assert not said


@pytest.mark.parametrize("n_steps,target,status", [(180, True, "undetermined"), (600, False, "absent")])
def test_every_frequency_has_a_status_when_nothing_can_be_judged(n_steps, target, status):
    result, _ = _backscatter(n_steps, sigma=1e7 if target else 0.)
    witness = result.settling_witness
    assert witness["status_per_frequency"] == [status]*len(FREQS) and all(witness["reason_per_frequency"])
    assert witness["status"] == status and result.settling_db is None


def test_a_reference_run_is_counted_and_a_memory_refusal_has_its_own_advice(monkeypatch):
    from rfx import ringdown
    plain, _ = _backscatter(1500, sigma=1e7)
    options = dict(sigma=1e7, subtract_incident_reference=True, phase_reference=(.012, .012, .012))
    phased, said = _backscatter(1500, **options)
    assert phased.settling_witness["status"] == "pass" and not said

    monkeypatch.setattr(ringdown, "IDENTIFY_MEMORY_BOUND_BYTES", 5e5)
    refused, said = _backscatter(1500, **options)
    np.testing.assert_array_equal(refused.monostatic_rcs, phased.monostatic_rcs)
    records = [int(re.search(r"record=(\d+)", r.settling_witness["reason"]).group(1))
               for r in (_backscatter(1500, sigma=1e7)[0], refused)]
    assert records[1] == 2*records[0] and plain.settling_witness["status"] == "pass"
    assert len(said) == 1 and "IDENTIFY_MEMORY_BOUND_BYTES" in said[0] and "twice the steps" not in said[0]


def _judged(growth):
    return _warned([5e9, 6e9], ["undetermined", "pass"], growth)


def _warned(freqs, statuses, growth):
    from rfx.measurement.rcs_settling import warn_unsettled
    n = len(freqs)
    witness = dict(freqs_hz=freqs, status_per_frequency=statuses, share_per_frequency=[1e-5]*n,
                   second_half_per_frequency=[growth]*n, reason_per_frequency=["growth required by fit"]*n,
                   advice="Run again")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_unsettled(witness, 2000)
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("settled", [(), (40,), (0, 7, 8, 20), tuple(range(1, 101, 2))])
def test_the_warning_names_every_frequency_that_may_change_and_no_other(settled):
    freqs = np.linspace(3e9, 7e9, 101)
    said, = _warned(freqs.tolist(), ["pass" if k in settled else "undetermined" for k in range(101)], .05)
    assert _named_in(said, freqs) == [f for k, f in enumerate(freqs) if k not in settled]


@pytest.mark.parametrize("settled", [(), (1,)])
def test_frequencies_that_differ_late_in_their_digits_are_told_apart(settled):
    freqs = np.array([5000001000., 5000002000., 5000003000.])
    said, = _warned(freqs.tolist(), ["pass" if k in settled else "undetermined" for k in range(3)], .05)
    assert _named_in(said, freqs) == [f for k, f in enumerate(freqs) if k not in settled]


def test_a_memory_refusal_does_not_say_that_a_longer_record_needs_more(monkeypatch):
    from rfx import ringdown
    monkeypatch.setattr(ringdown, "IDENTIFY_MEMORY_BOUND_BYTES", 2e7)
    refused, said = _backscatter(1500, sigma=1e7)
    judged, _ = _backscatter(3000, sigma=1e7)
    assert "witness-memory" in refused.settling_witness["reason"] and judged.settling_witness["status"] == "pass"
    assert len(said) == 1 and "more steps need more" not in said[0]


def test_an_undecided_frequency_warns_only_when_its_late_record_matters():
    assert not _judged(1e-4)
    said, = _judged(.05)
    assert "5 GHz" in said and "6 GHz" not in said


@pytest.mark.parametrize("source_end", [0, 451, 5000])
def test_the_steps_named_are_the_shortest_record_that_can_be_judged(source_end):
    bound = dict(tau_max=2.137e-9)
    n = steps_that_hold_echoes(source_end, bound, 1.907e-12)
    assert holds_echoes(n, source_end, bound, 1.907e-12)
    assert not holds_echoes(n-1, source_end, bound, 1.907e-12)
    assert steps_that_hold_echoes(source_end, dict(tau_max=np.inf), 1.907e-12) is None
