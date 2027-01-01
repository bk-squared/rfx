"""The closed-form reference must identify unsupported substrate responses (#3800)."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box
from rfx.errors import AccuracyWarning
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole
from rfx.sparams import _mixed_stages
from tests.unit.autodiff.test_msl_forward_identity import (
    FREQS,
    U,
    _build_planted_sim,
    _noop_eps_override,
)


def _insert(sim, name, x, end, **response):
    sim.add_material(name, eps_r=2.0, **response)
    sim.add(Box((x * U, 0, 0), (end * U, 12 * U, 2 * U)), material=name)


def _messages(caught):
    return [str(w.message) for w in caught if issubclass(w.category, AccuracyWarning)
            and "closed-form line impedance" in str(w.message)]


@pytest.mark.parametrize("mixed", [False, True])
def test_identify_only_the_material_on_each_port_line(monkeypatch, mixed):
    """Feed and first probe are at 2 and 12 cells on the left, 38 and 28 on the right."""
    sim, _ = _build_planted_sim(monkeypatch, 1.0)
    _insert(sim, "magnetic", 0, 14, mu_r=2.0)
    _insert(sim, "relaxation", 26, 40, debye_poles=[DebyePole(1.5, 1e-11)])
    if mixed:
        sim.add_port((20 * U, 2 * U, 0), "ez", impedance=50.0, excite=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if mixed:
            class SetupComplete(Exception):
                pass

            def stop_before_drives(*args, **kwargs):
                raise SetupComplete

            monkeypatch.setattr(_mixed_stages, "_check_mixed_flux", stop_before_drives)
            with pytest.raises(SetupComplete):
                sim.compute_mixed_s_matrix(freqs=FREQS, n_steps=1, skip_preflight=True)
        else:
            sim.compute_msl_s_matrix(freqs=FREQS, n_steps=1)
    messages = _messages(caught)
    assert len(messages) == 2
    assert any("MSL port 'msl_0' found mu_r != 1 in" in m for m in messages)
    assert any("MSL port 'msl_1' found Debye in" in m for m in messages)


def test_inactive_poles_and_device_beyond_the_probes_are_quiet(monkeypatch):
    sim, _ = _build_planted_sim(monkeypatch, 1.0)
    _insert(sim, "inactive", 0, 14, debye_poles=[DebyePole(0., 1e-11)])
    _insert(sim, "device", 19, 21, mu_r=2., debye_poles=[DebyePole(1., 1e-11)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.compute_msl_s_matrix(freqs=FREQS, n_steps=1)
    assert not _messages(caught)


@pytest.mark.parametrize("reverse", [False, True])
def test_override_does_not_suppress_the_pole_warning(monkeypatch, reverse):
    sim, _ = _build_planted_sim(monkeypatch, 1.0)
    omega = 2 * np.pi * 20e9
    _insert(sim, "resonator", 26, 40, lorentz_poles=[LorentzPole(omega, 1e8, omega**2)])
    eps = _noop_eps_override(sim)

    def phase(scale):
        result = sim.compute_msl_s_matrix(freqs=FREQS, n_steps=1, eps_override=eps * scale)
        return jnp.angle(result.S[1, 0, -1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        one = jnp.float32(1.)
        slope = jax.grad(phase)(one) if reverse else jax.jvp(phase, (one,), (one,))[1]
    assert np.isfinite(slope)
    messages = _messages(caught)
    assert len(messages) == 1
    assert "MSL port 'msl_1' found Lorentz" in messages[0]
