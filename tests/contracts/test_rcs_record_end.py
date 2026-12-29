"""compute_rcs says for which frequencies its record was too short, and never changes a value for it."""
import warnings

import numpy as np
import pytest

from rfx.core.yee import init_materials
from rfx.errors import AccuracyWarning
from rfx.grid import Grid
from rfx.measurement.rcs import compute_rcs
from rfx.measurement.record_end import holds_echoes, steps_that_hold_echoes

FREQS = np.array([5e9, 6e9, 7e9])


def _backscatter(n_steps, *, eps=1., sigma=0., **options):
    grid = Grid(freq_max=10e9, domain=(.024,)*3, dx=.002, cpml_layers=6)
    cells = (slice(10, 15),)*3
    m = init_materials(grid.shape)
    m = m._replace(eps_r=m.eps_r.at[cells].set(eps), sigma=m.sigma.at[cells].set(sigma))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = compute_rcs(grid, m, n_steps, f0=5e9, bandwidth=.8, cpml_layers=6, freqs=FREQS,
                             theta_obs=np.array([np.pi/2]), phi_obs=np.array([np.pi]), **options)
    return result, [str(w.message) for w in caught
                    if issubclass(w.category, AccuracyWarning) and "monostatic_rcs" in str(w.message)]


def test_a_ringing_target_is_named_until_its_record_is_long_enough():
    short, said = _backscatter(600, eps=30.)
    enough = short.settling_witness["enough_steps"]
    assert short.settling_witness["status"] == "undetermined"
    assert len(said) == 1 and "5, 6, 7 GHz" in said[0] and f"n_steps={enough} " in said[0]

    judged, said = _backscatter(enough, eps=30.)
    reference, _ = _backscatter(8*enough, eps=30.)
    witness = judged.settling_witness
    assert witness["enough_steps"] is None and witness["freqs_hz"] == FREQS.tolist()
    off = abs(judged.monostatic_rcs - reference.monostatic_rcs) > .09
    accepted = np.array(witness["status_per_frequency"]) == "pass"
    assert off.any() and not (off & accepted).any()
    for frequency in FREQS[off]:
        assert f"{frequency/1e9:g}" in said[0]


def test_a_settled_metal_target_passes_without_a_warning():
    result, said = _backscatter(1500, sigma=1e7)
    assert result.settling_witness["status"] == "pass" and result.settling_db <= -40
    assert not said


def _judged(growth):
    from rfx.measurement.rcs_settling import warn_unsettled
    witness = dict(freqs_hz=[5e9, 6e9], status_per_frequency=["undetermined", "pass"], share_per_frequency=[1e-5, 1e-5],
                   second_half_per_frequency=[growth, 1e-5], reason_per_frequency=["growth required by fit", ""],
                   enough_steps=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_unsettled(witness, 2000)
    return [str(w.message) for w in caught]


def test_an_undecided_frequency_warns_only_when_its_late_record_matters():
    assert not _judged(1e-4)
    said, = _judged(.05)
    assert "5 GHz" in said and "6 GHz" not in said


@pytest.mark.parametrize("source_end", [0, 451, 5000])
def test_enough_steps_is_the_shortest_record_that_can_be_judged(source_end):
    bound = dict(tau_max=2.137e-9)
    n = steps_that_hold_echoes(source_end, bound, 1.907e-12)
    assert holds_echoes(n, source_end, bound, 1.907e-12)
    assert not holds_echoes(n-1, source_end, bound, 1.907e-12)
    assert steps_that_hold_echoes(source_end, dict(tau_max=np.inf), 1.907e-12) is None
