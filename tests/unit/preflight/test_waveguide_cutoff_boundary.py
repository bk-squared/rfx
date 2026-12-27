"""The minimum-frequency advisory and the power-wave notice share a boundary."""

from dataclasses import replace
import math
import warnings

import jax.numpy as jnp
import pytest

from rfx.measurement.waveguide_power import WaveguideCutoffWarning, warn_power_waves
from rfx.preflight.waveguide import _preflight_entry_config
from tests.oracle.test_waveguide_one_driven_column import scene


@pytest.mark.parametrize("mesh", ["U1", "G1"], ids=["uniform", "graded"])
def test_advisory_and_notice_share_the_cutoff_of_the_mesh(mesh):
    sim = scene(mesh, amplitudes=(0.0, 1.0))
    air = _preflight_entry_config(sim, sim._waveguide_ports[0])
    dt = float(air.dt)
    edge = math.asin(math.pi * dt * float(air.f_cutoff)) / (math.pi * dt)
    assert edge * (1 - 1e-6) > air.f_cutoff
    for minimum, carries in ((float(air.f_cutoff), False), (edge * (1 - 1e-6), False), (edge * (1 + 1e-6), True)):
        findings, notices = _reports(sim, air, [minimum, 7.5e9])
        assert len(findings) == len(notices) == (0 if carries else 1)
        if not carries:
            assert "'p1'" in findings[0] and "no power wave" in findings[0]
            assert f"fc={edge / 1e9:.3f} GHz" in findings[0]
            assert "NaN" in findings[0] and "gradient" not in findings[0]
            assert "at or below cutoff" in notices[0] and "bins [0]" in notices[0]


def test_a_bin_above_the_mesh_limit_is_not_called_below_cutoff():
    sim = scene("U1", amplitudes=(0.0, 1.0))
    air = _preflight_entry_config(sim, sim._waveguide_ports[0])
    findings, notices = _reports(sim, air, [7.5e9, .6 / float(air.dt)])
    assert not findings
    assert "bins [1]" in notices[0]


def _reports(sim, air, bins):
    bins = jnp.asarray(bins, dtype=jnp.float32)
    sim._waveguide_ports = [replace(p, freqs=bins) for p in sim._waveguide_ports]
    findings = [str(issue) for issue in sim.preflight()
                if getattr(issue, "code", None) == "port_freqs_below_cutoff"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_power_waves((air._replace(freqs=bins),))
    return findings, [str(w.message) for w in caught if issubclass(w.category, WaveguideCutoffWarning)]
