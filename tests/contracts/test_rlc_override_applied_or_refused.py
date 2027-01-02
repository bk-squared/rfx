"""forward(rlc_values_override=) applies every entry it accepts and refuses the rest before stepping."""

import jax
import numpy as np
import pytest

import rfx
from rfx.errors import RfxRefusal, RfxUnsupported

N_STEPS = 200


GRADED = 1e-3 * np.array([1.0] * 5 + [1.1, 1.0, 0.9] + [1.0] * 4)


def _sim(mesh="uniform", **declared):
    sim = rfx.Simulation(freq_max=10e9, domain=(0.012, 0.012, 0.012), dx=1e-3,
                         boundary="cpml", cpml_layers=6,
                         **(dict(dz_profile=GRADED) if mesh == "graded" else {}))
    sim.add_lumped_rlc((0.006, 0.006, 0.0065), "ez", **declared)
    sim.add_source((0.004, 0.006, 0.0065), "ez",
                   waveform=rfx.GaussianPulse(f0=5e9, bandwidth=0.8), amplitude_kind="current")
    sim.add_probe((0.006, 0.006, 0.0065), "ez")
    return sim


def _record(sim, override=None):
    return np.asarray(sim.forward(n_steps=N_STEPS, skip_preflight=True,
                                  rlc_values_override=override).time_series)


@pytest.fixture
def before_step(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("stepping started before the override was refused")
    monkeypatch.setattr(jax.lax, "scan", forbidden)
    monkeypatch.setattr(jax.lax, "while_loop", forbidden)


REFUSED = {
    "L_on_element_without_L": (dict(R=50.0), {0: {"L": 2e-9}},
                               RfxUnsupported, r"declared without \(L=0\)"),
    "C_on_element_without_C": (dict(R=50.0, topology="parallel"), {0: {"C": 1e-12}},
                               RfxUnsupported, r"declared without \(C=0\)"),
    "R_on_folded_element_without_R": (dict(C=1e-12, topology="parallel"), {0: {"R": 10.0}},
                                      RfxUnsupported, r"declared without \(R=0\)"),
    "index_counted_from_one": (dict(R=50.0), {1: {"R": 10.0}},
                               RfxRefusal, r"index 1 names no lumped RLC element"),
    "index_far_out": (dict(R=50.0), {3: {"R": 10.0}},
                      RfxRefusal, r"index 3 names no lumped RLC element"),
    "unknown_key": (dict(R=50.0), {0: {"X": 10.0}},
                    RfxRefusal, r"key 'X' is not 'R', 'L' or 'C'"),
    "zero_inductance": (dict(R=50.0, L=2e-9), {0: {"L": 0.0}},
                        RfxRefusal, r"finite and positive"),
    "zero_folded_resistance": (dict(R=50.0), {0: {"R": 0.0}},
                               RfxRefusal, r"finite and positive"),
    "negative_resistance_in_series_solve": (dict(R=50.0, L=2e-9), {0: {"R": -5.0}},
                                            RfxRefusal, r"finite and non-negative"),
}


@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("case", sorted(REFUSED))
def test_unapplied_entry_is_refused_before_stepping(before_step, case, mesh):
    declared, override, kind, message = REFUSED[case]
    with pytest.raises(kind, match=message):
        _sim(mesh, **declared).forward(n_steps=N_STEPS, skip_preflight=True,
                                       rlc_values_override=override)


APPLIED = {
    "R_on_folded_resistor": (dict(R=50.0), {0: {"R": 10.0}}, dict(R=10.0)),
    "R_on_series_LC_declared_without_R": (dict(L=2e-9, C=1e-12), {0: {"R": 10.0}},
                                          dict(R=10.0, L=2e-9, C=1e-12)),
    "L_on_series_RL": (dict(R=50.0, L=2e-9), {0: {"L": 8e-9}}, dict(R=50.0, L=8e-9)),
    "None_keeps_declared_L": (dict(R=50.0), {0: {"L": None}}, dict(R=50.0)),
}


@pytest.mark.parametrize("case", sorted(APPLIED))
def test_accepted_entry_runs_as_if_declared(case):
    declared, override, equivalent = APPLIED[case]
    overridden = _record(_sim(**declared), override)
    np.testing.assert_array_equal(overridden, _record(_sim(**equivalent)), err_msg=case)
    if override[0] != {"L": None}:
        base = _record(_sim(**declared))
        assert np.max(np.abs(overridden - base)) > 1e-3 * np.max(np.abs(base)), case
