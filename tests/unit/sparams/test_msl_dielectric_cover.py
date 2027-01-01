"""A dielectric touching the trace changes the line assumed for S."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box
from rfx.errors import AccuracyWarning
from rfx.sparams import _mixed_stages
from tests.unit.autodiff.test_msl_forward_identity import (
    FREQS,
    U,
    _build_planted_sim,
    _noop_eps_override,
)


def _covers(caught):
    return [str(w.message) for w in caught if issubclass(w.category, AccuracyWarning)
            and "dielectric cover" in str(w.message)]


@pytest.mark.parametrize("mixed", [False, True])
def test_only_the_port_with_cover_in_its_shift_section_warns(monkeypatch, mixed):
    sim, _ = _build_planted_sim(monkeypatch, 1.0)
    sim.add_material("cover", eps_r=3.2)
    for x, end, z in [(0, 14, 2), (19, 21, 2), (26, 40, 3)]:
        sim.add(Box((x * U, 0, z * U), (end * U, 12 * U, (z + 1) * U)),
                material="cover")
    if mixed:
        sim.add_port((20 * U, 2 * U, 0), "ez", impedance=50., excite=False)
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
    warning, = _covers(caught)
    assert "MSL port 'msl_0'" in warning
    assert "assume air above the trace" in warning


@pytest.mark.parametrize("covered", [False, True])
def test_cover_follows_the_permittivity_used_by_forward(monkeypatch, covered):
    sim, _ = _build_planted_sim(monkeypatch, 1.0)
    air = _noop_eps_override(sim)
    sim.add_material("laminate", eps_r=4.4)
    sim.add(Box((26 * U, 0, 2 * U), (40 * U, 12 * U, 3 * U)), material="laminate")
    delta = _noop_eps_override(sim) - air

    def phase(scale):
        result = sim.compute_msl_s_matrix(freqs=FREQS, n_steps=1, eps_override=air + scale * delta)
        return jnp.angle(result.S[1, 0, -1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value, slope = jax.value_and_grad(phase)(jnp.float32(covered))
    assert np.isfinite(value) and np.isfinite(slope)
    messages = _covers(caught)
    assert len(messages) == int(covered)
    if covered:
        assert "MSL port 'msl_1'" in messages[0]
