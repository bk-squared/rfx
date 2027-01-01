"""Physics anchor for the public coax one-port settling witness."""

import sys

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation
from rfx.errors import AccuracyWarning
from rfx.sources.sources import GaussianPulse


SHORTEST_ECHO_RECORD = 2852


def _run(n_steps, termination="short", *, probe_start_cells=None, probe_spacing_cells=None):
    sim = Simulation(
        freq_max=10e9, domain=(0.008, 0.008, 0.048), dx=0.0004, boundary="cpml",
    )
    sim.add_coaxial_port(
        (0.004, 0.004, 0.024), face="top", pin_length=0.005,
        pin_radius=0.000635, outer_radius=0.002055,
        waveform=GaussianPulse(f0=5e9, bandwidth=1.2),
    )
    return sim.compute_coaxial_line_reflection(
        termination=termination, n_steps=n_steps, freqs=jnp.linspace(4e9, 6e9, 5),
        probe_start_cells=probe_start_cells, probe_spacing_cells=probe_spacing_cells,
    )


@pytest.mark.slow_physics
def test_short_line_settling_after_feed_absorbs_return():
    """Reject the short record and require a settled return on the 48 mm line."""
    with pytest.warns(AccuracyWarning, match=r"ring-down settling witness NOT PASSED .*n_steps=700\b"):
        in_transit = _run(700)
    settled = _run(3000)
    results = {700: in_transit, 3000: settled}
    expected_channels = {f"coax/plane{k}/V" for k in range(12)} | {"probe0"}
    for n_steps, result in results.items():
        print(
            f"short n_steps={n_steps}: settling_db={result.settling_db}, "
            f"status={result.settling_witness['status']}", file=sys.stderr,
        )
    for n_steps, result in results.items():
        assert set(result.settling_witness["per_record_db"]) == expected_channels, n_steps

    assert np.isfinite(settled.settling_db)
    assert settled.settling_db <= -40.0, settled.settling_db
    assert settled.settling_witness["status"] == "pass"

    witness = in_transit.settling_witness
    if witness["status"] == "fail":
        assert np.isfinite(in_transit.settling_db)
        assert in_transit.settling_db > -40.0, in_transit.settling_db
    else:
        assert witness["status"] == "undetermined", witness["status"]
        assert np.isnan(in_transit.settling_db), in_transit.settling_db
        assert witness["reason"].strip()


@pytest.mark.slow_physics
def test_matched_line_settling_uses_source_end():
    """The shortest accepted matched record covers every channel at -40 dB.

    The feed's end layer has relative permeability 1 + 0.5 / 2.1, and the rule
    takes the highest index in the model for the whole 48 mm domain, so 2.05
    round trips take 1425.994 steps. The last 1426 steps of 2852 qualify. At
    2851 steps, rounding the midpoint to 1426 leaves only 1425 steps.
    """
    result = _run(SHORTEST_ECHO_RECORD, termination="matched")
    print(
        f"matched n_steps={SHORTEST_ECHO_RECORD}: settling_db={result.settling_db}, "
        f"status={result.settling_witness['status']}", file=sys.stderr,
    )
    expected_channels = {f"coax/plane{k}/V" for k in range(12)} | {"probe0"}
    assert set(result.settling_witness["per_record_db"]) == expected_channels
    assert result.settling_db <= -40.0, result.settling_db
    assert result.settling_witness["status"] == "pass"


def test_a_record_that_ends_while_the_line_rings_does_not_pass():
    """After 500 steps |S11| of a short is off 1 by more than 0.1, so ``status`` may not say ``passed``."""
    with pytest.warns(AccuracyWarning, match="ring-down settling witness NOT PASSED"):
        result = _run(500)
    assert np.max(np.abs(np.abs(result.s11) - 1)) > 0.1
    assert result.annulus_cells >= 3.5 and np.all(result.recurrence_residual <= 0.1)
    assert result.status == {"fail": "contaminated", "undetermined": "undetermined"}[result.settling_witness["status"]]
