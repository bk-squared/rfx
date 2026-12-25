"""Physics anchor for the public coax one-port settling witness."""

import sys

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation
from rfx.sources.sources import GaussianPulse


SHORTEST_ECHO_RECORD = 2564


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


class _FiniteShortTail(AssertionError):
    pass


@pytest.mark.xfail(
    strict=True, raises=_FiniteShortTail,
    reason="#3653 the 700-step short reports a finite failure where the test requires NaN",
)
@pytest.mark.slow_physics
def test_short_line_settling_after_feed_absorbs_return():
    """A short sends the pulse back to the feed resistor on a 48 mm domain.
    At 700 steps (0.53 ns), the record is too short to establish settling,
    so the witness must not pass and settling_db must be nan.
    At 3000 steps (2.29 ns), it must read at most -40 dB with status "pass".
    """
    results = {n_steps: _run(n_steps) for n_steps in (700, 3000)}
    expected_channels = {f"coax/plane{k}/V" for k in range(12)} | {"probe0"}
    for n_steps, result in results.items():
        print(
            f"short n_steps={n_steps}: settling_db={result.settling_db}, "
            f"status={result.settling_witness['status']}", file=sys.stderr,
        )
    for n_steps, result in results.items():
        assert set(result.settling_witness["per_record_db"]) == expected_channels, n_steps

    in_transit = results[700]
    assert in_transit.settling_witness["status"] != "pass"

    settled = results[3000]
    assert np.isfinite(settled.settling_db)
    assert settled.settling_db <= -40.0, settled.settling_db
    assert settled.settling_witness["status"] == "pass"

    try:
        assert np.isnan(in_transit.settling_db), in_transit.settling_db
    except AssertionError as exc:
        if (in_transit.settling_witness["status"] == "fail"
                and np.isfinite(in_transit.settling_db) and in_transit.settling_db > -40.0):
            raise _FiniteShortTail(in_transit.settling_db) from exc
        raise


@pytest.mark.slow_physics
def test_matched_line_settling_uses_source_end():
    """The shortest accepted matched record covers every channel at -40 dB.

    On the 48 mm domain, 2.05 round trips take 1281.566 steps. The last
    1282 steps of 2564 qualify, starting after the source ends at 567.
    At 2563 steps, rounding the midpoint to 1282 leaves only 1281 steps.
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
