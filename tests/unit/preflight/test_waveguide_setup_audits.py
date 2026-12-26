"""Falsifiers for the two waveguide S-parameter setup audits (post-v1.8 item 2).

Both checks speak in INPUT units — times, lengths,
indices, and the knob value that changes them — so every number a message
prints can be recomputed here from the fixture's declared dimensions and the
grid the runner builds, with no FDTD anywhere in this file.

The independent oracles used below:

* the TE10 discrete cutoff of an ``N``-cell PEC guide,
  ``(c / 2a) * sinc(pi / 2N)``, computed from ``A_M`` and the rung's ``N``
  rather than read back off the port config (measured agreement with
  ``WaveguidePortConfig.f_cutoff``: 2.5e-14 relative);
* ``far_path``, ``v_g``, ``tau_far`` and ``T`` recomputed from the fixture
  constants and ``Grid.dt`` / ``Grid.num_timesteps``;
* the mirror sums recomputed from the runner's OWN plane arithmetic
  (``_build_waveguide_port_config`` for ``ref_x`` / ``probe_x``,
  ``apply_waveguide_port_e`` / ``apply_waveguide_port_h`` for the two source
  planes), never from a literal typed into this file.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import re
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.api._preflight import WAVEGUIDE_DEFAULT_NUM_PERIODS

from tests import _waveguide_chain_battery_fixture as F
from tests._printed_numbers import agrees, printed_after, significant_figures


C0 = 299_792_458.0
FINE_RUNG_INDEX = 2
RUNG_M = F.DX_LADDER[FINE_RUNG_INDEX]
RUNG_N = F.N_LADDER[FINE_RUNG_INDEX]


def _sinc(x: float) -> float:
    return 1.0 if x == 0.0 else math.sin(x) / x


def _analytic_te10_cutoff_hz(n_cells: int) -> float:
    """Discrete TE10 cutoff of an ``n_cells``-wide PEC guide of width ``A_M``."""
    return (C0 / (2.0 * F.A_M)) * _sinc(math.pi / (2 * n_cells))


def _built(dut: str = "thru", dx: float = RUNG_M, num_periods: float = 20.0):
    """``(sim, grid, cfgs, n_steps)`` through the RUNNER's own builders."""
    sim = F.build_simulation(dut, dx)
    grid = sim._build_grid()
    n_steps = int(grid.num_timesteps(num_periods))
    cfgs = [sim._build_waveguide_port_config(e, grid, jnp.asarray(F.FREQS), n_steps)
            for e in sim._waveguide_ports]
    return sim, grid, cfgs, n_steps


def _collect(sim, method: str, **kwargs):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        getattr(sim, method)(warnings, **kwargs)
    return [w.message for w in rec]


def _codes(msgs):
    return [getattr(m, "code", None) for m in msgs]


def _number_after(text: str, marker: str) -> float:
    """First float printed after ``marker`` in a check message."""
    tail = text.split(marker, 1)[1]
    return float(re.search(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", tail).group(0))



def test_analytic_cutoff_is_an_independent_oracle_for_the_port_config():
    """The sinc cutoff this file computes IS the port's own discrete cutoff.

    Everything below leans on it, so it is asserted first: if this drifts, the
    tau_far numbers checked later are being compared against the wrong band
    edge, not against a wrong check.
    """
    _sim, _grid, cfgs, _n = _built()
    for cfg in cfgs:
        assert float(cfg.f_cutoff) == pytest.approx(
            _analytic_te10_cutoff_hz(RUNG_N), rel=1e-6)


def test_record_shorter_than_one_round_trip_is_error_severity():
    """The port's discrete-solve cutoff can round differently from the analytic cutoff.

    Differentiate the time and axial sine symbols of the Yee mesh.
    """
    num_periods = 10.0
    sim, grid, cfgs, n_steps = _built(num_periods=num_periods)

    f_min = float(min(F.FREQS))
    f_c = _analytic_te10_cutoff_hz(RUNG_N)
    dt = float(grid.dt)
    stepped = math.sin(math.pi * f_min * dt) / (math.pi * dt)
    u = math.pi * float(grid.dx) / C0 * math.sqrt(stepped**2 - f_c**2)
    v_g = C0 * math.sqrt((1.0 - (f_c / stepped) ** 2) * (1.0 - u**2)) / math.cos(math.pi * f_min * dt)
    pad_m = int(grid.pad_x_hi) * float(grid.dx)
    far_path = (F.DOMAIN_X_M - F.PORT_LEFT_X_M) + pad_m
    tau_far = 2.0 * far_path / v_g
    T = n_steps * dt
    ratio = T / tau_far
    assert ratio < 1.0, ratio

    msgs = _collect(sim, "_validate_cfg_record_vs_far_boundary",
                    freqs=F.FREQS, num_periods=num_periods,
                    grid=grid, cfgs=cfgs, n_steps=n_steps)
    hits = [m for m in msgs
            if m.code == "record_shorter_than_far_boundary_round_trip"]
    assert len(hits) == 2, _codes(msgs)
    assert all(m.severity == "error" for m in hits)

    left = next(m for m in hits if m.loc == "waveguide_port[0]")
    text = str(left)
    assert "ends BEFORE the far-boundary round trip" in text
    assert _number_after(text, "T/tau_far = ") == pytest.approx(ratio, rel=1e-4)
    assert _number_after(text, "far_path = ") == pytest.approx(
        far_path * 1e3, rel=1e-4)
    assert _number_after(text, "tau_far = 2 x far_path / v_g = ") == pytest.approx(
        tau_far * 1e9, rel=1e-4)
    assert _number_after(text, "T = ") == pytest.approx(T * 1e9, rel=1e-4)
    assert _number_after(text, "v_g(f_min)/c = ") == pytest.approx(
        v_g / C0, rel=1e-4)
    assert _number_after(text, "f_min = ") == pytest.approx(f_min / 1e9, rel=1e-4)
    assert _number_after(text, "cutoff f_c = ") == pytest.approx(f_c / 1e9, rel=1e-4)
    assert _number_after(text, "absorber pad ") == pytest.approx(
        pad_m * 1e3, rel=1e-4)
    required = int(math.ceil(3.0 * tau_far * float(grid.freq_max)))
    assert f"num_periods >= {required} makes T/tau_far >= 3" in text
    assert (int(grid.num_timesteps(required)) * float(grid.dt)) / tau_far >= 3.0

    for label, value in (("far_path = ", far_path * 1e3), ("T/tau_far = ", ratio)):
        tokens = printed_after(text, label)
        assert all(agrees(t, value) for t in tokens), (label, tokens, value)
        assert all(t == f"{float(t):.4g}" for t in tokens), (label, tokens)
        assert all(significant_figures(t) >= significant_figures(f"{value:.4g}")
                   for t in tokens), (label, tokens, f"{value:.4g}")


def test_record_notice_uses_axial_group_velocity_and_rejects_mesh_stop_band():
    sim = Simulation(freq_max=12e9, domain=(.04, .02, .12), dx=.002, dz_profile=np.full(30, .004),
                     boundary=dict(x="pec", y="pec", z="cpml"), cpml_layers=8)
    sim.add_waveguide_port(.02, direction="+z", f0=10e9, freqs=np.array([10e9]))
    messages = _collect(sim, "_validate_cfg_record_vs_far_boundary", freqs=[10e9], n_steps=50)
    hit, = (m for m in messages if m.code == "record_shorter_than_far_boundary_round_trip")
    assert _number_after(str(hit), "v_g(f_min)/c = ") == pytest.approx(.8627285, rel=1e-5)
    assert _number_after(str(hit), "tau_far = 2 x far_path / v_g = ") == pytest.approx(1.0207, rel=1e-4)
    assert "num_periods >= 37" in str(hit)
    messages = _collect(sim, "_validate_cfg_record_vs_far_boundary", freqs=[45e9], n_steps=50)
    assert "record_far_boundary_band_above_mesh_limit" in _codes(messages)
    assert "record_shorter_than_far_boundary_round_trip" not in _codes(messages)


def test_record_three_round_trips_long_draws_no_finding():
    """The other half of the falsifier: the same fixture, a longer record."""
    num_periods = 80.0
    sim, grid, cfgs, n_steps = _built(num_periods=num_periods)
    msgs = _collect(sim, "_validate_cfg_record_vs_far_boundary",
                    freqs=F.FREQS, num_periods=num_periods,
                    grid=grid, cfgs=cfgs, n_steps=n_steps)
    assert "record_shorter_than_far_boundary_round_trip" not in _codes(msgs)


def test_band_below_the_port_cutoff_reports_that_and_no_ratio():
    sim, grid, cfgs, n_steps = _built()
    f_c = _analytic_te10_cutoff_hz(RUNG_N)
    below = np.linspace(0.70 * f_c, 0.95 * f_c, 5)
    msgs = _collect(sim, "_validate_cfg_record_vs_far_boundary",
                    freqs=below, num_periods=20.0,
                    grid=grid, cfgs=cfgs, n_steps=n_steps)
    codes = _codes(msgs)
    assert codes.count("record_far_boundary_band_below_cutoff") == 2, codes
    assert "record_shorter_than_far_boundary_round_trip" not in codes
    text = str(msgs[0])
    assert "NO T/tau_far ratio is reported" in text
    assert _number_after(text, "f_min = ") == pytest.approx(
        float(below.min()) / 1e9, rel=1e-4)


def test_unreadable_launch_direction_is_skipped_with_a_note():
    """A port whose direction cannot be read never raises; the surviving
    port's message carries the one-line note naming it."""
    sim, grid, cfgs, n_steps = _built(num_periods=10.0)
    broken = [cfgs[0], cfgs[1]._replace(direction="?")]
    msgs = _collect(sim, "_validate_cfg_record_vs_far_boundary",
                    freqs=F.FREQS, num_periods=10.0,
                    grid=grid, cfgs=broken, n_steps=n_steps)
    hits = [m for m in msgs
            if m.code == "record_shorter_than_far_boundary_round_trip"]
    assert len(hits) == 1 and hits[0].loc == "waveguide_port[0]"
    assert "waveguide_port[1]" in str(hits[0])
    assert "launch direction could not be read" in str(hits[0])



def _runner_plane_sums(grid, cfgs):
    """The four index sums, from the runner's own plane arithmetic.

    ``apply_waveguide_port_e`` puts the E correction of either port at
    ``x_index`` and ``apply_waveguide_port_h`` puts the ``+`` port's H
    correction at ``x_index - 1``; ``ref_x`` / ``probe_x`` come off the config
    already signed by direction.
    """
    plus = next(c for c in cfgs if str(c.direction).startswith("+"))
    minus = next(c for c in cfgs if str(c.direction).startswith("-"))
    return {
        "source E plane": int(plus.x_index) + int(minus.x_index),
        "source H plane": (int(plus.x_index) - 1) + int(minus.x_index),
        "reference probe plane": int(plus.ref_x) + int(minus.ref_x),
        "measurement probe plane": int(plus.probe_x) + int(minus.probe_x),
    }


def test_mirror_audit_is_silent_on_a_mirrored_pair():
    """A dual node at (j+0.5)*d mirrors to j' = n_axis - 2 - j."""
    sim, grid, cfgs, n_steps = _built()
    n_axis = int(grid.shape[0])
    sums = _runner_plane_sums(grid, cfgs)

    assert sums["source E plane"] == n_axis - 1
    assert sums["source H plane"] == n_axis - 2
    assert sums["reference probe plane"] == n_axis - 1
    assert sums["measurement probe plane"] == n_axis - 1

    msgs = _collect(sim, "_validate_cfg_port_index_mirror_covariance",
                    freqs=F.FREQS, grid=grid, cfgs=cfgs, n_steps=n_steps)
    assert msgs == [], [str(m) for m in msgs]


def test_one_port_moved_one_cell_fires_the_asymmetry_warning():
    """The moved port shifts every primal plane by one cell, so their sums are one above the covariant value."""
    sim = F.build_simulation("thru", RUNG_M)
    grid = sim._build_grid()
    n_steps = int(grid.num_timesteps(20.0))
    moved = dataclasses.replace(
        sim._waveguide_ports[1],
        x_position=F.PORT_RIGHT_X_M + RUNG_M,
    )
    sim._waveguide_ports[1] = moved
    cfgs = [sim._build_waveguide_port_config(e, grid, jnp.asarray(F.FREQS), n_steps)
            for e in sim._waveguide_ports]

    msgs = _collect(sim, "_validate_cfg_port_index_mirror_covariance",
                    freqs=F.FREQS, grid=grid, cfgs=cfgs, n_steps=n_steps)
    hits = [m for m in msgs if m.code == "port_index_mirror_asymmetry"]
    assert hits, _codes(msgs)
    named = " | ".join(str(m) for m in hits)
    for plane in ("reference probe plane", "measurement probe plane"):
        assert plane in named
    n_axis = int(grid.shape[0])
    sums = _runner_plane_sums(grid, cfgs)
    assert sums["reference probe plane"] == n_axis
    hit = next(m for m in hits if "reference probe plane" in str(m))
    assert f"sum = {n_axis}" in str(hit)
    assert f"covariant sum is {n_axis - 1}" in str(hit)


def test_single_port_axis_is_silent():
    sim = Simulation(freq_max=F.FREQ_MAX_HZ,
                     domain=(F.DOMAIN_X_M, F.A_M, F.B_M),
                     dx=F.DX_COARSE, boundary="cpml", cpml_layers=8)
    sim.add_waveguide_port(F.PORT_LEFT_X_M, direction="+x", mode=(1, 0),
                           mode_type="TE", freqs=jnp.asarray(F.FREQS),
                           f0=F.F0_HZ, bandwidth=F.BANDWIDTH)
    grid = sim._build_grid()
    n_steps = int(grid.num_timesteps(20.0))
    cfgs = [sim._build_waveguide_port_config(e, grid, jnp.asarray(F.FREQS), n_steps)
            for e in sim._waveguide_ports]
    msgs = _collect(sim, "_validate_cfg_port_index_mirror_covariance",
                    freqs=F.FREQS, grid=grid, cfgs=cfgs, n_steps=n_steps)
    assert msgs == []



def test_preflight_sparameters_waveguide_carries_the_audits():
    """The audits reach the report, advisory, with .ok still True.

    The T/tau_far ~ 1.06 quoted here is at ``WAVEGUIDE_DEFAULT_NUM_PERIODS``
    (20.0), which is what ``preflight_sparameters`` evaluates at because it is
    ``compute_waveguide_s_matrix``'s own default. It is NOT the fixture's own
    record: ``F.NUM_PERIODS`` is 40, which puts the same rung at T/tau_far
    ~ 2.12 — still a warning, since the threshold is 3.
    """
    sim = F.build_simulation("thru", RUNG_M)
    report = sim.preflight_sparameters(calculator="waveguide")
    codes = [i.code for i in report]
    assert "record_shorter_than_far_boundary_round_trip" in codes
    assert report.ok and not report.errors
    assert len(report.errors) + len(report.warnings) + len(report.infos) == len(report)
    assert not report.infos
    assert all(i.code == "record_shorter_than_far_boundary_round_trip"
               for i in report.warnings)
    grid = sim._build_grid()
    assert F.NUM_PERIODS == 40.0
    assert (int(grid.num_timesteps(F.NUM_PERIODS)) * float(grid.dt)) / (
        int(grid.num_timesteps(WAVEGUIDE_DEFAULT_NUM_PERIODS))
        * float(grid.dt)) == pytest.approx(2.0, rel=2e-3)



def test_strict_does_not_raise_on_a_healthy_two_port_guide():
    """The falsifier for the review's HIGH finding.

    A strict gate keyed on emptiness would raise on a correct waveguide
    setup that carries an advisory. This one has advisories and no error.
    """
    sim = F.build_simulation("thru", F.DX_LADDER[0])
    report = sim.preflight_sparameters(calculator="waveguide", strict=True)
    assert not report.errors
    assert report.warnings
    assert report.ok


def test_strict_raises_when_an_error_severity_finding_is_present():
    """The other half: a record shorter than one round trip still stops it.

    A thicker absorber pushes the far wall out without lengthening the record,
    so T/tau_far falls below 1 at the same evaluation default.
    """
    sim = F.build_simulation("thru", F.DX_LADDER[0], cpml_layers=30)
    with pytest.raises(ValueError) as excinfo:
        sim.preflight_sparameters(calculator="waveguide", strict=True)
    text = str(excinfo.value)
    assert "error-severity issue(s)" in text
    assert "record ends BEFORE the far-boundary round trip" in text



def test_builder_exception_skips_the_audits_and_says_so(monkeypatch):
    sim = F.build_simulation("thru", F.DX_LADDER[0])

    def _boom(*_a, **_k):
        raise RuntimeError("mode solve exploded")

    monkeypatch.setattr(type(sim), "_build_waveguide_port_config",
                        _boom, raising=True)
    report = sim.preflight_sparameters(calculator="waveguide")
    skipped = [i for i in report if i.code == "waveguide_setup_audit_skipped"]
    assert len(skipped) == 1, [i.code for i in report]
    assert skipped[0].severity == "warning"
    assert "mode solve exploded" in str(skipped[0])
    assert "UNCHECKED" in str(skipped[0])
    assert [i.code for i in report] == ["waveguide_setup_audit_skipped"]
    assert report.ok


def test_default_num_periods_mirrors_the_live_extractor_signature():
    live = inspect.signature(
        Simulation.compute_waveguide_s_matrix).parameters["num_periods"].default
    assert WAVEGUIDE_DEFAULT_NUM_PERIODS == live


@pytest.mark.parametrize("factor,reported", [(0.9, False), (1.1, True)])
def test_reference_plane_mirror_tolerance_on_both_sides(factor, reported):
    sim, grid, cfgs, n_steps = _built()
    left, right = sim._waveguide_ports
    tolerance = 0.5 * RUNG_M
    sim._waveguide_ports[0] = dataclasses.replace(left, reference_plane=F.PORT_LEFT_X_M)
    sim._waveguide_ports[1] = dataclasses.replace(
        right, reference_plane=F.DOMAIN_X_M - F.PORT_LEFT_X_M + factor * tolerance)
    messages = _collect(sim, "_validate_cfg_port_index_mirror_covariance",
                        freqs=F.FREQS, grid=grid, cfgs=cfgs, n_steps=n_steps)
    hits = [m for m in messages if m.code == "port_index_mirror_asymmetry"
            and "reference plane (" in str(m)]
    assert bool(hits) == reported
