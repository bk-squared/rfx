"""Tests for inverse-design preflight checks (issue #30).

Covers the four new checks:
  1. Tightened minimum-resolution thresholds (5 cells PEC / 10 cells dielectric)
  2. NTFF ↔ PEC overlap (hard error)
  3. NTFF near-field gap < λ/4 (warning)
  4. AD memory estimate via ``sim.estimate_ad_memory`` / ``check_ad_memory``
"""

from __future__ import annotations

import warnings

import pytest

from rfx.api import Simulation, AD_MemoryEstimate
from rfx.api._ad_memory_types import ADMemoryUnavailable
from rfx.geometry.csg import Box


C = 2.998e8


def test_ntff_public_preflight_integer_hz_above_int32():
    import jax
    import numpy as np

    def check(freqs):
        sim = Simulation(freq_max=10e9, domain=(0.040,) * 3, dx=0.002,
                         boundary="cpml", cpml_layers=2, snap="declared")
        sim.add(Box((0.016,) * 3, (0.024,) * 3), material="pec")
        sim.add_ntff_box((0.006,) * 3, (0.034,) * 3, freqs=freqs)
        return sim.preflight(strict=False, check_ntff=True, check_ad_memory=False)

    with jax.enable_x64(False):
        reference = check([8.55e9])
        assert reference.ok
        faces = [issue for issue in reference if issue.code == "ntff_near_field"]
        assert len(faces) == 6
        assert all("f_max=8.55GHz" in str(issue) for issue in faces)
        assert check([8_550_000_000]).to_dict() == reference.to_dict()
        bins = np.array([1_000_000_000, 8_550_000_000, 2_000_000_000], dtype=np.int64)
        assert check(bins).to_dict() == check(bins.astype(float)).to_dict()
        unsigned = check([np.uint32(2_505_000_001)])
        assert any(issue.code == "ntff_near_field" and "f_max=2.51GHz" in str(issue)
                   for issue in unsigned)


def test_ntff_public_preflight_traced_frequency_list_uses_declared_maximum():
    import jax
    import jax.numpy as jnp
    from rfx.sources.sources import GaussianPulse

    messages = []

    def check(f):
        sim = Simulation(freq_max=10e9, domain=(0.04,) * 3, dx=0.002, boundary="cpml")
        sim.add_source((0.02,) * 3, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=0.8),
                       amplitude_kind="field")
        sim.add_ntff_box((0.008,) * 3, (0.032,) * 3, freqs=[f, 0.5 * f])
        report = sim.preflight(strict=False, check_ntff=True)
        messages.extend(str(issue) for issue in report if "NTFF face x_lo" in str(issue))
        return f

    jax.make_jaxpr(check)(jnp.float32(5e9))
    assert len(messages) == 1
    assert "f_max=10.00GHz" in messages[0]


def _sane_sim(freq_max=5e9, domain=(0.04, 0.04, 0.04)):
    sim = Simulation(freq_max=freq_max, domain=domain, boundary="cpml",
                     cpml_layers=8, dx=C / freq_max / 20.0)
    sim.add_port((domain[0] / 2, domain[1] / 2, domain[2] / 2), "ez")
    sim.add_probe((domain[0] / 2 + 2e-3, domain[1] / 2, domain[2] / 2), "ez")
    return sim


def test_ad_memory_trace_error_is_an_aggregated_issue(monkeypatch):
    sim = _sane_sim()
    baseline = sim.preflight(strict=False)
    cause = "AD memory carry could not be read: request trace failed"

    def refuse(*args, **kwargs):
        raise ADMemoryUnavailable(cause)

    monkeypatch.setattr(sim, "estimate_ad_memory", refuse)
    report = sim.preflight(strict=False, check_ad_memory=True, n_steps_for_memory=1000)
    assert list(report[:-1]) == list(baseline)
    issue = report[-1]
    assert (issue.severity, issue.code, str(issue)) == ("error", "ad_memory", cause)
    with pytest.raises(ValueError, match=cause):
        sim.preflight(strict=True, check_ad_memory=True, n_steps_for_memory=1000)


def test_ad_memory_argument_error_propagates():
    with pytest.raises(ValueError, match="n_steps must be positive") as error:
        _sane_sim().preflight(strict=False, check_ad_memory=True, n_steps_for_memory=0)
    assert type(error.value) is ValueError


def test_ntff_pec_overlap_rejects():
    """NTFF face crossing a PEC bbox must raise an error."""
    sim = _sane_sim()
    cell = C / 5e9 / 20.0
    sim.add(Box((2 * cell, 2 * cell, 3 * cell), (12 * cell, 12 * cell, 14 * cell)),
                     material="pec")
    assert 3 * cell < 0.024 < 14 * cell, 'The 24 mm NTFF face must lie strictly inside the PEC z bounds.'
    sim.add_ntff_box(
        corner_lo=(0.010, 0.010, 0.024),
        corner_hi=(0.030, 0.030, 0.035),
        n_freqs=4,
    )
    with pytest.raises(ValueError, match="NTFF face"):
        sim.preflight(strict=True)

    issues = sim.preflight(strict=False)
    assert any("NTFF face" in s and "PEC" in s for s in issues), issues


def test_ntff_near_field_gap_warns():
    """NTFF box 2 cells above a source should warn about λ/4 gap."""
    freq_max = 5e9
    dx = C / freq_max / 20.0
    sim = Simulation(freq_max=freq_max, domain=(0.04, 0.04, 0.04),
                     boundary="cpml", cpml_layers=8, dx=dx)
    src_z = 0.020
    sim.add_port((0.020, 0.020, src_z), "ez")
    sim.add_probe((0.025, 0.020, src_z), "ez")
    sim.add_ntff_box(
        corner_lo=(0.010, 0.010, src_z + 2 * dx),
        corner_hi=(0.030, 0.030, src_z + 3 * dx),
        n_freqs=4,
    )
    issues = sim.preflight(strict=False)
    assert any("λ/4" in s or "lambda/4" in s.lower() or "near-field" in s
               for s in issues), (
        "Expected a λ/4 near-field warning, got: " + "\n".join(issues)
    )


def test_ad_memory_estimate_reasonable():
    """40×40×40 @ 3GHz: estimate must be > 0 and < 10GB (checkpointed).
    At n_steps=10000 the non-checkpointed value must be much larger.
    """
    freq_max = 3e9
    dx = C / freq_max / 20.0
    extent = 40 * dx
    sim = Simulation(freq_max=freq_max, domain=(extent, extent, extent),
                     boundary="cpml", cpml_layers=6, dx=dx)
    sim.add_port((extent / 2, extent / 2, extent / 2), "ez")
    sim.add_probe((extent / 2 + dx, extent / 2, extent / 2), "ez")

    est_small = sim.estimate_ad_memory(500, available_memory_gb=40.0)
    assert isinstance(est_small, AD_MemoryEstimate)
    assert est_small.forward_gb > 0
    assert 0 < est_small.ad_checkpointed_gb < 10.0
    est_big = sim.estimate_ad_memory(10000, available_memory_gb=40.0)
    assert est_big.ad_full_gb > 5 * est_big.ad_checkpointed_gb


def test_preflight_passes_on_clean_setup():
    """A sane patch-antenna-ish sim triggers no ERROR / NTFF warnings.

    The original 5 GHz / 60 mm-cube version pre-2026-05-07 was not
    actually sane: the GP was sub-cell (2 mm at dx≈3 mm = 0.7 cells),
    the NTFF box reached into the 24 mm-thick x-CPML, and after the
    NTFF λ/2 near-field guardrail landed (NTFF face must be ≥ λ/2
    from any source), the 60 mm-cube domain at 5 GHz left no room
    for a sane NTFF box at all (λ/2 = 30 mm, full domain = 60 mm).
    Bumped to 10 GHz / 60 mm cube so λ/2 = 15 mm and a real
    1-cell-margin NTFF box fits clear of CPML and clear of the
    near field on every face.
    At 10 GHz, every NTFF face is at least 17 mm from the source, beyond the 15 mm half-wavelength.
    """
    freq_max = 10e9
    dx = C / freq_max / 20.0
    extent = 0.060
    sim = Simulation(freq_max=freq_max, domain=(extent, extent, extent),
                     boundary="cpml", cpml_layers=8, dx=dx)
    sim.add(Box((0.012, 0.012, 0.012), (0.048, 0.048, 0.024)),
                     material="pec")
    sim.add_port((0.030, 0.030, 0.027), "ez")
    sim.add_probe((0.032, 0.030, 0.027), "ez")
    sim.add_ntff_box(
        corner_lo=(0.013, 0.013, 0.044),
        corner_hi=(0.047, 0.047, 0.047),
        n_freqs=4,
    )
    issues = sim.preflight(strict=False)
    bad = [s for s in issues
           if s.startswith("ERROR:")
           or "NTFF face" in s
           or "λ/4" in s
           or "λ/2" in s]
    assert not bad, "Clean setup should not trip new checks: " + "\n".join(bad)


def test_waveguide_resolution_warns():
    """Dielectric block whose ``cells_per_λ_eff`` is below the P1.5
    threshold (10) should warn — the rule fires on per-axis effective
    wavelength, not on per-dimension cell count.

    Original WR-90 setup (eps_r=2.2 / freq_max=10 GHz / dx=2 mm) gave
    ~10.1 cells/λ_eff, marginally above the threshold; the warning was
    silent and the assertion never tested the rule. Bumped eps_r to 3.0
    so cells_per_λ_eff ≈ 8.7 and P1.5 actually fires.
    """
    freq_max = 10e9
    dx = 2e-3
    sim = Simulation(freq_max=freq_max, domain=(0.05, 0.05, 0.05),
                     boundary="cpml", cpml_layers=6, dx=dx)
    sim.add_material("diel", eps_r=3.0)
    sim.add(Box((0.010, 0.010, 0.010),
                         (0.010 + 0.01016, 0.010 + 0.02286, 0.040)),
                     material="diel")
    sim.add_port((0.015, 0.020, 0.025), "ez")
    sim.add_probe((0.018, 0.020, 0.025), "ez")
    issues = sim.preflight(strict=False)
    assert any(
        "dielectric" in s
        and ("cells per λ_eff" in s or "phase-accurate" in s)
        for s in issues
    ), "Expected a dielectric resolution warning: " + "\n".join(issues)



def _pec_overlap_sim(*, aligned=False):
    """The test_ntff_pec_overlap_rejects config, reused for tier tests."""
    sim = _sane_sim()
    cell = C / 5e9 / 20.0
    lo, hi = (((2 * cell, 2 * cell, 3 * cell), (12 * cell, 12 * cell, 14 * cell))
              if aligned else ((0.005, 0.005, 0.010), (0.035, 0.035, 0.040)))
    sim.add(Box(lo, hi),
                     material="pec")
    sim.add_ntff_box(
        corner_lo=(0.010, 0.010, 0.024),
        corner_hi=(0.030, 0.030, 0.035),
        n_freqs=4,
    )
    return sim


def test_advisory_tier_keeps_gap_warning_drops_pec_error():
    """check_ntff="advisory" = λ/4 advisories WITHOUT the PEC hard error.

    This is run()'s tier (issue #303): the near-field advisory is
    physics-relevant to any far-field computation, while the PEC-overlap
    structural error stays an inverse-design (forward/optimize/explicit
    preflight) gate.
    """
    issues_adv = _pec_overlap_sim(aligned=True).preflight(check_ntff="advisory")
    assert not any("PEC" in s and "NTFF face" in s for s in issues_adv), (
        "advisory tier must not run the PEC-overlap error check: "
        + "\n".join(issues_adv))

    freq_max = 5e9
    dx = C / freq_max / 20.0
    sim = Simulation(freq_max=freq_max, domain=(0.04, 0.04, 0.04),
                     boundary="cpml", cpml_layers=8, dx=dx)
    src_z = 0.020
    sim.add_port((0.020, 0.020, src_z), "ez")
    sim.add_ntff_box(
        corner_lo=(0.010, 0.010, src_z + 2 * dx),
        corner_hi=(0.030, 0.030, src_z + 3 * dx),
        n_freqs=4,
    )
    issues = sim.preflight(check_ntff="advisory")
    assert any("near-field" in s or "λ/4" in s for s in issues), (
        "advisory tier must keep the λ/4 gap advisory: " + "\n".join(issues))


def test_run_auto_preflight_surfaces_ntff_advisories():
    """run() now WARNS on NTFF near-field configs instead of silence (#303).

    Previously run() skipped the NTFF family (check_ntff=False) and printed
    "All checks passed", contradicting explicit sim.preflight() on the same
    configuration. The advisory must be a non-blocking UserWarning: the run
    completes.
    """
    freq_max = 5e9
    dx = C / freq_max / 20.0
    sim = Simulation(freq_max=freq_max, domain=(0.04, 0.04, 0.04),
                     boundary="cpml", cpml_layers=8, dx=dx)
    src_z = 0.020
    sim.add_port((0.020, 0.020, src_z), "ez")
    sim.add_ntff_box(
        corner_lo=(0.010, 0.010, src_z + 2 * dx),
        corner_hi=(0.030, 0.030, src_z + 3 * dx),
        n_freqs=4,
    )
    with pytest.warns(UserWarning, match=r"\[run\] preflight found"):
        result = sim.run(n_steps=3)
    assert result is not None


def test_run_does_not_hard_fail_on_ntff_pec_overlap():
    """The PEC-overlap ERROR stays off run()'s tier (historical contract)."""
    sim = _pec_overlap_sim(aligned=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sim.run(n_steps=3)
    assert result is not None


def test_probe_on_ntff_face_is_not_a_culprit():
    """Passive DFT probes are excluded from the near-field culprits (#303).

    A probe ON the box face previously produced a 0.00mm 'radiating/
    scattering structure' advisory. Config keeps every face >= λ/2 from the
    SOURCE (x_lo gap 35mm > λ/2 = 30mm; other faces tangentially out of
    scope), so with probes excluded the report must carry no NTFF finding.
    """
    freq_max = 5e9
    domain = (0.10, 0.10, 0.10)
    sim = Simulation(freq_max=freq_max, domain=domain, boundary="cpml",
                     cpml_layers=8, dx=C / freq_max / 20.0)
    sim.add_port((0.010, 0.060, 0.060), "ez")
    sim.add_probe((0.045, 0.060, 0.060), "ez")
    sim.add_ntff_box(
        corner_lo=(0.045, 0.045, 0.045),
        corner_hi=(0.075, 0.075, 0.075),
        n_freqs=4,
    )
    issues = sim.preflight()
    ntff_issues = [s for s in issues if "NTFF face" in s]
    assert ntff_issues == [], (
        "probe-on-face must not be an NTFF culprit: " + "\n".join(ntff_issues))


def test_zero_issue_summary_line_is_honest(capsys):
    """The all-clear line states which NTFF tier actually ran (#303)."""
    def _clean_sim():
        """A radius-less wire port draws wire_port_no_radius, preventing a fully clean report."""
        from rfx.sources.sources import GaussianPulse
        sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02),
                         dx=0.02 / 15, boundary="cpml", cpml_layers=8)
        sim.add_port(position=(0.0093, 0.0093, 0.0093), component="ez",
                     impedance=50.0,
                     waveform=GaussianPulse(f0=5e9, bandwidth=0.9),
                     extent=0.004,
                     radius=0.1e-3)
        return sim

    assert _clean_sim().preflight() == []
    assert "All checks passed." in capsys.readouterr().out

    assert _clean_sim().preflight(check_ntff="advisory") == []
    assert "NTFF advisory tier" in capsys.readouterr().out

    assert _clean_sim().preflight(check_ntff=False) == []
    assert "NTFF checks skipped" in capsys.readouterr().out



def _microstrip_sim(port_extent_m: float,
                    trace_z_lo_m: float = 1.0e-3,
                    trace_z_hi_m: float = 1.5e-3) -> Simulation:
    """Minimal air-microstrip: PEC trace at z in [1.0, 1.5] mm, dx=0.5 mm.

    A vertical ez wire port from z=0 rasterizes (production
    ``_wire_port_cells``) to Ez edges of 0.5 mm with sample centers at
    z = 0.25/0.75/1.25/... mm; extent 2.0 mm -> 4 edges, midpoint edge
    center z = 1.25 mm INSIDE the default trace (the measured #314
    corruption case); extent 1.5 mm -> 3 edges, midpoint center z =
    0.75 mm in the substrate gap BUT the TOP edge (center 1.25 mm) is
    inside the trace — the #313 dead-extent-cell geometry (issue #319).
    ``trace_z_lo_m``/``trace_z_hi_m`` move/thicken the trace for the
    clean and both-dead variants.

    Every extent here is one cell longer than this fixture carried before
    #931 R8. The GEOMETRY each test names is unchanged — the same edges,
    the same dead ones — because the extent used to be endpoint-INCLUSIVE
    and drove one edge past its declared end; it is half-open in edges
    now, so the declaration has to state the length it actually wanted.
    """
    sim = Simulation(freq_max=10e9, domain=(0.016, 0.010, 0.006),
                     boundary="cpml", cpml_layers=6, dx=0.5e-3)
    sim.add(Box((0.004, 0.003, trace_z_lo_m), (0.012, 0.007, trace_z_hi_m)),
            material="pec")
    sim.add_port(position=(0.008, 0.005, 0.0), component="ez",
                 impedance=50.0, extent=port_extent_m)
    return sim


def _by_code(issues, code):
    return [s for s in issues if getattr(s, "code", None) == code]


def test_wire_midpoint_in_pec_warns():
    issues = _microstrip_sim(2.0e-3).preflight()
    hits = [s for s in issues if "MIDPOINT" in s and "PEC" in s]
    assert hits, (
        "extent=2.0mm puts the midpoint probe cell (z=1.25mm) inside the "
        "trace [1.0,1.5]mm — the #314 warning must fire: "
        + "\n".join(issues))


def test_wire_midpoint_in_gap_does_not_warn():
    """extent=1.5mm keeps the MIDPOINT (z=0.75mm) in the gap — no #314
    warning. (The top extent cell IS dead on this geometry; that is the
    separate #319 advisory, covered below.)"""
    issues = _microstrip_sim(1.5e-3).preflight()
    hits = [s for s in issues if "MIDPOINT" in s]
    assert hits == [], (
        "extent=1.5mm keeps the midpoint (z=0.75mm) in the gap — no #314 "
        "warning expected: " + "\n".join(hits))



def test_wire_dead_extent_cell_warns_with_live_count():
    """The #313 geometry: extent=1.5mm -> 3 edges (centers 0.25/0.75/1.25
    mm); the TOP edge sits inside the trace [1.0,1.5]mm while the midpoint
    (0.75mm) is clean. The #319 dead-extent advisory must fire with
    n_live/n = 2/3, the post-#318-fix semantics (dead cells EXCLUDED from
    the resistance distribution / drive / normalization), and the
    historical pre-fix Z0*(n_live/n) = 33.3-ohm citation; the #314
    midpoint warning must NOT fire."""
    issues = _microstrip_sim(1.5e-3).preflight()
    dead = _by_code(issues, "wire_port_dead_extent_cells")
    assert len(dead) == 1, (
        "expected exactly one dead-extent advisory, got: "
        + "\n".join(str(s) for s in issues))
    assert "2/3" in dead[0] and "excluded" in dead[0], (
        "dead-extent advisory must report n_live/n = 2/3 and the "
        f"post-#318 excluded-from-distribution semantics: {dead[0]}")
    assert "33.3" in dead[0], (
        "dead-extent advisory must keep the historical pre-fix "
        f"Z0*(n_live/n) = 33.3-ohm citation (issue #313): {dead[0]}")
    assert not _by_code(issues, "wire_port_midpoint_in_pec"), (
        "midpoint is clean on this geometry — #314 must stay silent")


def test_wire_midpoint_only_dead_keeps_midpoint_warning_only():
    """Regression (#314) + documented #319/#318 behavior: when ONLY the
    midpoint edge is dead (extent=2.0mm -> 4 edges, only z=1.25mm inside
    the trace), the strong midpoint warning fires and the dead-extent
    advisory (reserved for NON-midpoint dead cells) does not. (The #318
    live-cell split still excludes that dead midpoint from sigma/drive —
    the advisory split here is about which WARNING fires.)"""
    issues = _microstrip_sim(2.0e-3).preflight()
    assert _by_code(issues, "wire_port_midpoint_in_pec"), (
        "#314 midpoint warning must still fire: "
        + "\n".join(str(s) for s in issues))
    assert not _by_code(issues, "wire_port_dead_extent_cells"), (
        "only the midpoint cell is dead — the dead-extent advisory is "
        "reserved for non-midpoint dead cells")


def test_wire_port_all_cells_live_is_silent():
    """Trace raised to [1.5,2.0]mm: all 3 edge centers (0.25/0.75/1.25mm)
    are live — neither wire-port-in-PEC warning fires."""
    issues = _microstrip_sim(1.5e-3, trace_z_lo_m=1.5e-3,
                             trace_z_hi_m=2.0e-3).preflight()
    hits = (_by_code(issues, "wire_port_midpoint_in_pec")
            + _by_code(issues, "wire_port_dead_extent_cells"))
    assert hits == [], (
        "fully-live wire port must be silent: "
        + "\n".join(str(s) for s in hits))


def test_wire_midpoint_and_other_cell_dead_fires_both():
    """Documented #319/#318 behavior for the combined case: a thick trace
    [0.5,1.5]mm with extent=2.0mm kills edges 0.75mm AND 1.25mm (the
    midpoint) -> BOTH warnings fire, and the dead-extent live count
    includes the midpoint cell (n_live/n = 2/4; historical pre-#318-fix
    termination citation ~25.0 ohm), because the live split does not care
    which cell holds the probe."""
    issues = _microstrip_sim(2.0e-3, trace_z_lo_m=0.5e-3,
                             trace_z_hi_m=1.5e-3).preflight()
    assert _by_code(issues, "wire_port_midpoint_in_pec"), (
        "midpoint (z=1.25mm) is inside the thick trace — #314 must fire: "
        + "\n".join(str(s) for s in issues))
    dead = _by_code(issues, "wire_port_dead_extent_cells")
    assert len(dead) == 1, (
        "non-midpoint cell (z=0.75mm) is also dead — #319 must fire: "
        + "\n".join(str(s) for s in issues))
    assert "2/4" in dead[0] and "25.0" in dead[0], (
        "dead-extent live count must include the dead midpoint cell "
        f"(n_live/n = 2/4; historical pre-fix citation 25.0 ohm): {dead[0]}")


@pytest.mark.parametrize("kind,wall", [("volume", 0.004), ("volume", 0.008),
                                       ("sheet", 0.006)])
def test_ntff_face_on_realized_conductor_wall(kind, wall):
    sim = Simulation(freq_max=10e9, domain=(0.016,) * 3, dx=0.001,
                     boundary="cpml", cpml_layers=2, snap="declared")
    lo = (0.0042, 0.0042, 0.0042) if kind == "volume" else (0.006, 0.0042, 0.0042)
    hi = (0.0082, 0.0082, 0.0082) if kind == "volume" else (0.006, 0.0082, 0.0082)
    sim.add(Box(lo, hi), material="pec")
    sim.add_ntff_box((wall, 0.0081, 0.003), (0.013, 0.013, 0.013), n_freqs=2)
    assert sim.preflight().by_code("ntff_pec_overlap")


def test_ntff_traced_mesh_uses_declared_conductor_bounds():
    import jax
    import jax.numpy as jnp

    findings = []

    def check(profile):
        sim = Simulation(freq_max=10e9, domain=(0.016,) * 3, dx=0.001,
                         dz_profile=profile, boundary="cpml", cpml_layers=2,
                         snap="declared")
        sim.add(Box((0.0042,) * 3, (0.0082,) * 3), material="pec")
        sim.add_ntff_box((0.004, 0.0081, 0.003), (0.013,) * 3, n_freqs=2)
        assert sim._campaign_ctx().error == "traced-mesh"
        findings.extend(sim.preflight().by_code("ntff_pec_overlap"))
        return jnp.sum(profile)

    jax.jit(check)(jnp.full(16, 1e-3))
    assert len(findings) == 1
    message = str(findings[0])
    assert "NTFF face y_lo at 8.10mm" in message
    assert "y walls at [4.200, 8.200] mm" in message
    assert "NTFF face x_lo" not in message


def test_passive_probe_near_ntff_does_not_cause_near_field_warning():
    sim = Simulation(freq_max=10e9, domain=(0.020,) * 3, dx=0.001,
                     boundary="cpml", cpml_layers=2)
    sim.add_probe((0.0041, 0.010, 0.010), "ez")
    sim.add_ntff_box((0.004,) * 3, (0.016,) * 3, n_freqs=2)
    assert sim.preflight().by_code("ntff_near_field") == []

