"""The minimum-frequency advisory and the power-wave notice share a boundary."""

from dataclasses import replace
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.waveguide_power import WaveguideCutoffWarning, warn_power_waves
from rfx.preflight.waveguide import _preflight_entry_config
from tests.oracle.test_waveguide_one_driven_column import scene


@pytest.mark.parametrize("mesh", ["U1", "G1"], ids=["uniform", "graded"])
def test_cutoff_rounded_up_to_stored_bin(mesh):
    sim = scene(mesh, amplitudes=(0.0, 1.0))
    air = _preflight_entry_config(sim, sim._waveguide_ports[0])
    cutoff = np.float32(air.f_cutoff)
    assert float(cutoff) > air.f_cutoff
    above = np.nextafter(cutoff, np.float32(np.inf))
    for minimum in (cutoff, above):
        bins = jnp.asarray([minimum, 7.5e9], dtype=jnp.float32)
        sim._waveguide_ports = [replace(p, freqs=bins) for p in sim._waveguide_ports]
        findings = [str(issue) for issue in sim.preflight()
                    if getattr(issue, "code", None) == "port_freqs_below_cutoff"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_power_waves((air._replace(freqs=bins),))
        notices = [str(w.message) for w in caught if issubclass(w.category, WaveguideCutoffWarning)]
        if minimum == cutoff:
            assert len(findings) == len(notices) == 1
            assert "'p1'" in findings[0] and "no power wave" in findings[0]
            assert "NaN" in findings[0] and "gradient" not in findings[0]
            assert "at or below cutoff" in notices[0] and "bins [0]" in notices[0]
        else:
            assert not findings and not notices
