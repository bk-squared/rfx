"""Build-only #1138 contract: solved edges decide acceptance, not node span.
In test_realized_volume_join_and_vacuum_gap, the joined Box is off its electric walls.
"""
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.mesh_edges import edge_aware_profiles
from rfx.preflight.pec_geometry import _sheet_solved_spans
from rfx.preflight._common import _fmt_len


CODE = "sheet_effective_size"
DOMAIN = (0.02, 0.02, 0.006)
DX = 0.001


def _build(*, inset=0.0, aligned=False, snap="strict", graded=False):
    sheet = Box((0.005 + inset, 0.005 + inset, 0.003),
                (0.015 - inset, 0.015 - inset, 0.003))
    profiles = edge_aware_profiles(DOMAIN, DX, sheets=[sheet]) if aligned else {}
    if graded:
        profiles["dz_profile"] = np.full(6, DX)
    sim = Simulation(10e9, DOMAIN, dx=DX, boundary="pec", snap=snap, **profiles)
    sim.add(sheet, material="pec")
    sim.add_source((0.002, 0.002, 0.002), component="ez")
    return sim


class _ReachedRunner(Exception):
    pass


def _stub_runners(monkeypatch):
    calls = []

    def runner(*args, **kwargs):
        calls.append(True)
        raise _ReachedRunner

    monkeypatch.setattr("rfx.runners.uniform.run_uniform", runner)
    monkeypatch.setattr(Simulation, "_run_nonuniform", runner)
    monkeypatch.setattr(Simulation, "_forward_from_materials", runner)
    monkeypatch.setattr(Simulation, "_forward_nonuniform_from_materials", runner)
    return calls


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("inset", [0.0, 2e-6])
@pytest.mark.parametrize("graded", [False, True])
def test_strict_refuses_inset_and_on_node_sheets(monkeypatch, inset, entry, graded, before_step):
    calls = _stub_runners(monkeypatch)
    sim = _build(inset=inset, graded=graded)
    report = sim.preflight()
    row, = report.by_code(CODE)
    assert row.severity == "error"
    assert "rfx.mesh_edges.edge_aware_profiles" in str(row)
    assert 'Simulation(..., snap="declared")' in str(row)
    assert not report.ok
    with pytest.raises(ValueError, match="conductor sheet dimension"):
        kwargs = {"compute_s_params": False} if entry == "run" else {}
        getattr(sim, entry)(n_steps=1, **kwargs)
    assert not calls


def test_edge_aware_sheet_proceeds(monkeypatch):
    calls = _stub_runners(monkeypatch)
    sim = _build(inset=2e-6, aligned=True)
    assert not sim.preflight().by_code(CODE)
    with pytest.raises(_ReachedRunner):
        sim.run(n_steps=1, compute_s_params=False)
    assert calls == [True]


def test_declared_acceptance_is_recorded_and_changes_no_solved_numbers(monkeypatch):
    calls = _stub_runners(monkeypatch)
    strict, accepted = _build(), _build(snap="declared")
    row, = accepted.preflight().by_code(CODE)
    assert row.severity == "warning"
    before, after = strict.realized_geometry(), accepted.realized_geometry()
    assert before.snap == "strict"
    assert after.snap == "declared"
    for a, b in zip(before.entities, after.entities, strict=True):
        assert a.axes == b.axes
        np.testing.assert_array_equal(a.mask, b.mask)
    for a, b in zip(before.nodes, after.nodes, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(_ReachedRunner):
        accepted.run(n_steps=1, compute_s_params=False)
    assert calls == [True]


@pytest.mark.parametrize("inset,aligned", [(0.0, False), (2e-6, False), (2e-6, True)])
def test_verdict_spans_equal_public_record_per_entity_axis(inset, aligned):
    """The on-node span gains 0.707 cell, versus an inset loss of 1.293 cells."""
    sim = _build(inset=inset, aligned=aligned)
    sim.add_thin_conductor(Box((0.004, 0.004, 0.004), (0.016, 0.016, 0.004)))
    sim.add_thin_conductor(Box((-0.001, 0.006, 0.005), (0.021, 0.014, 0.005)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = sim.realized_geometry()
    spanning = record.entities[-1].axes[0]
    assert spanning.free_ends == (False, False)
    assert spanning.comparison_bounds_m == spanning.bounds_m
    assert spanning.extent_m == pytest.approx(
        spanning.comparison_bounds_m[1] - spanning.comparison_bounds_m[0])
    ctx = sim._campaign_ctx()
    actual = {(e.label, "xyz"[a]): (span.lo, span.hi)
              for e, a, span in _sheet_solved_spans(ctx, ctx.interior_pec_entries())}
    expected = {(e.label, a.axis): a.bounds_m for e in record.entities
                if e.kind == "sheet" for a in e.axes if a.axis != "xyz"[e.plane[0]]}
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key] == expected[key], key
    findings = sim.preflight().by_code(CODE)
    offenders = []
    for e in record.entities:
        for a in e.axes:
            bounds = a.comparison_bounds_m or a.declared_bounds_m
            drawn = bounds[1] - bounds[0]
            if drawn <= 0 or a.axis == "xyz"[e.plane[0]]:
                continue
            residual = (a.extent_m - drawn) / drawn
            if abs(residual) > 0.01:
                offenders.append((e, a, drawn, residual))
    assert len(findings) == bool(offenders)
    if offenders:
        message = str(findings[0])
        assert message.startswith(f"{len(offenders)} conductor sheet dimension(s)")
        for e, a, drawn, residual in offenders:
            assert f"{e.label} '{e.name}' {a.axis}: drawn {_fmt_len(drawn)}" in message
            assert f"solved as {_fmt_len(a.extent_m)} ({residual:+.2%})" in message
    if not aligned:
        axis = record.entities[0].axes[0]
        assert axis.extent_m == pytest.approx((10 if inset == 0 else 8) * DX + 0.5 * np.sqrt(2) * DX)


@pytest.mark.parametrize("value", [None, "", "warn", "STRICT", 1])
def test_snap_validation(value):
    with pytest.raises(ValueError, match="snap must be"):
        Simulation(10e9, DOMAIN, snap=value)


@pytest.mark.parametrize("boundary", ["pec", "cpml"])
@pytest.mark.parametrize("side", ["lo", "hi"])
@pytest.mark.parametrize("outside", [0.0, 0.001])
def test_domain_face_ends_compare_only_the_drawing_inside_domain(monkeypatch, boundary, side, outside):
    calls = _stub_runners(monkeypatch)
    lo, hi = ((-outside, 0.015) if side == "lo" else (0.005, DOMAIN[0] + outside))
    sheet = Box((lo, 0.005, 0.003), (hi, 0.015, 0.003))
    profiles = edge_aware_profiles(DOMAIN, DX, sheets=[sheet], normal_cell=DX)
    sim = Simulation(10e9, DOMAIN, dx=DX, boundary=boundary, cpml_layers=2, **profiles)
    sim.add(sheet, material="pec")
    sim.add_source((0.002, 0.002, 0.002), component="ez")
    record = sim.realized_geometry()
    axis = record.entities[0].axes[0]
    assert axis.declared_bounds_m == (lo, hi)
    assert axis.comparison_bounds_m == (
        (axis.bounds_m[0], hi) if side == "lo" else (lo, axis.bounds_m[1]))
    assert axis.free_ends == ((False, True) if side == "lo" else (True, False))
    drawn = axis.comparison_bounds_m[1] - axis.comparison_bounds_m[0]
    assert axis.extent_m == pytest.approx(drawn, abs=1e-12)
    ctx = sim._campaign_ctx()
    for e, a, span in _sheet_solved_spans(ctx, ctx.interior_pec_entries()):
        public = record.entities[0].axes[a]
        assert span.comparison_bounds(e.lo[a], e.hi[a], sim._domain[a]) == public.comparison_bounds_m
        assert (span.free_lo, span.free_hi) == public.free_ends
    assert not sim.preflight().by_code(CODE)
    with pytest.raises(_ReachedRunner):
        sim.run(n_steps=1, compute_s_params=False)
    assert calls == [True]


def test_five_line_patch_reports_only_in_domain_free_edge_residuals():
    sim = Simulation(4e9, (0.08, 0.06, 0.02), boundary="cpml", cpml_layers=8, dx=0.005)
    sim.add(Box((-0.019, -0.0145, 0.0008), (0.019, 0.0145, 0.0008)), material="pec")
    row, = sim.preflight().by_code(CODE)
    assert row.severity == "error"
    assert f"drawn {_fmt_len(0.019)}" in str(row)
    assert f"drawn {_fmt_len(0.0145)}" in str(row)
    assert "-11.75%" in str(row)
    assert "-18.84%" in str(row)
    axes = sim.realized_geometry().entities[0].axes
    assert axes[0].extent_m == pytest.approx(0.015 + 0.25 * np.sqrt(2) * 0.005)
    assert axes[1].extent_m == pytest.approx(0.010 + 0.25 * np.sqrt(2) * 0.005)


@pytest.mark.parametrize("join", ["butted_off_node", "butted_on_node", "overlap", "tee"])
@pytest.mark.parametrize("misregistered", [False, True])
def test_composite_only_free_ends_decide_verdict(monkeypatch, join, misregistered):
    calls = _stub_runners(monkeypatch)
    seam = 0.010 if join == "butted_on_node" else 0.0103
    first = Box((0.003, 0.005, 0.003), (seam, 0.015, 0.003))
    second = Box((seam - (0.002 if join == "overlap" else 0),
                  0.008 if join == "tee" else 0.005, 0.003),
                 (0.017, 0.012 if join == "tee" else 0.015, 0.003))
    profiles = edge_aware_profiles(DOMAIN, DX, sheets=[first, second], normal_cell=DX)
    sim = Simulation(10e9, DOMAIN, dx=DX, boundary="pec", **profiles)
    if misregistered:
        second = Box(second.corner_lo, (0.0168, second.corner_hi[1], 0.003))
    for sheet in (first, second):
        sim.add(sheet, material="pec")
    sim.add_source((0.002, 0.002, 0.002), component="ez")
    findings = sim.preflight().by_code(CODE)
    assert bool(findings) == misregistered
    record = sim.realized_geometry()
    assert record.entities[1].axes[0].free_ends == (False, True)
    for entity in record.entities:
        for axis in entity.axes:
            if axis.free_ends is None:
                continue
            comparison = axis.comparison_bounds_m
            residual = axis.extent_m - (comparison[1] - comparison[0])
            free_residual = sum(sign * delta for sign, delta, free in
                                zip((-1, 1), axis.face_residual_m, axis.free_ends, strict=True)
                                if free)
            assert residual == pytest.approx(free_residual, abs=1e-15)
    if misregistered:
        with pytest.raises(ValueError, match="conductor sheet dimension"):
            sim.run(n_steps=1, compute_s_params=False)
        assert not calls
    else:
        with pytest.raises(_ReachedRunner):
            sim.run(n_steps=1, compute_s_params=False)
        assert calls == [True]


def test_declared_survives_design_and_convergence_rebuild(monkeypatch):
    from rfx.interop import design_to_dict, simulation_from_design
    from rfx.convergence import quick_convergence

    original = _build(snap="declared")
    document = design_to_dict(original)
    assert document["solver"]["snap"] == "declared"
    restored = simulation_from_design(document)
    assert restored.realized_geometry().snap == "declared"
    assert restored.preflight().by_code(CODE)[0].severity == "warning"

    def study(*, sim_factory, **kwargs):
        for dx in (DX, DX / 2):
            rebuilt = sim_factory(dx)
            assert rebuilt._snap == "declared"
            assert rebuilt.realized_geometry().snap == "declared"
            assert all(row.severity == "warning" for row in rebuilt.preflight().by_code(CODE))
        return "rebuilt"

    monkeypatch.setattr("rfx.convergence.convergence_study", study)
    assert quick_convergence(restored) == "rebuilt"
    del document["solver"]["snap"]
    assert simulation_from_design(document)._snap == "strict"


def test_config_carries_snap():
    from rfx.config.loader import _build_simulation_kwargs

    cfg = {"frequency": {"freq_max": 10e9}, "domain": DOMAIN, "snap": "declared"}
    assert Simulation(**_build_simulation_kwargs(cfg))._snap == "declared"
    cfg["snap"] = "invalid"
    with pytest.raises(ValueError, match="snap must be"):
        Simulation(**_build_simulation_kwargs(cfg))


@pytest.mark.parametrize("side", ["lo", "hi"])
@pytest.mark.parametrize("gap", [0, 1, 2])
@pytest.mark.parametrize("face_shift", [0.0, 0.0002])
def test_realized_volume_join_and_vacuum_gap(monkeypatch, side, gap, face_shift):
    """The free end is drawn 0.35 cell beyond its last node on the uniform x axis and solved 0.354, within the 1 % bar."""
    calls = _stub_runners(monkeypatch)
    lo, hi = 0.00465, 0.012 - gap * DX
    block_lo, block_hi = 0.012 + face_shift, 0.015
    if side == "lo":
        lo, hi = DOMAIN[0] - hi, DOMAIN[0] - lo
        block_lo, block_hi = DOMAIN[0] - block_hi, DOMAIN[0] - block_lo
    sheet = Box((lo, 0.0083, 0.003), (hi, 0.0117, 0.003))
    block = Box((block_lo, 0.006, 0), (block_hi, 0.014, DOMAIN[2]))
    profiles = edge_aware_profiles(DOMAIN, DX, sheets=[sheet], axes="y", normal_cell=DX)
    sim = Simulation(10e9, DOMAIN, dx=DX, boundary="pec", **profiles)
    sim.add(sheet, material="pec")
    sim.add(block, material="pec")
    sim.add_source((0.002, 0.002, 0.002), component="ez")
    record = sim.realized_geometry()
    axis = record.entities[0].axes[0]
    expected = (True, True) if gap else ((True, False) if side == "hi" else (False, True))
    assert axis.free_ends == expected
    ctx = sim._campaign_ctx()
    span = next(span for e, a, span in _sheet_solved_spans(ctx, ctx.interior_pec_entries()) if a == 0)
    assert (span.free_lo, span.free_hi) == axis.free_ends
    assert (span.lo, span.hi) == axis.bounds_m
    assert span.comparison_bounds(lo, hi, DOMAIN[0]) == axis.comparison_bounds_m
    assert bool(sim.preflight().by_code(CODE)) == bool(gap)
    spacing, = sim.preflight().by_code("sheet_cavity_spacing")
    assert spacing.severity == "error"
    if gap:
        with pytest.raises(ValueError, match="conductor sheet dimension"):
            sim.run(n_steps=1, compute_s_params=False)
        assert not calls
    else:
        with pytest.raises(ValueError, match="parallel PEC cavity faces"):
            sim.run(n_steps=1, compute_s_params=False)
        assert not calls


def test_vertical_sheet_refusal_names_z_profile_remedy():
    domain = (0.02, 0.02, 0.02)
    sheet = Box((0.012, 0.008, 0.006), (0.012, 0.012, 0.014))
    sim = Simulation(10e9, domain, dx=DX, boundary="pec")
    sim.add(sheet, material="pec")
    row, = sim.preflight().by_code(CODE)
    assert ' z: drawn ' in str(row)
    assert 'axes="xyz"' in str(row)
    assert "dz_profile=" in str(row)
    assert "equal_normal_cells=True" in str(row)
    aligned = Simulation(10e9, domain, dx=DX, boundary="pec",
                         **edge_aware_profiles(domain, DX, sheets=[sheet], axes="xyz",
                                               equal_normal_cells=True))
    aligned.add(sheet, material="pec")
    assert not aligned.preflight().by_code(CODE)


@pytest.mark.parametrize("snap,skip", [("strict", False), ("declared", False),
                                       ("strict", True), ("declared", True)])
def test_coax_msl_sheet_verdict_before_runner(monkeypatch, snap, skip, before_step):
    from tests._coax_msl_instrument_fixture import (
        build_instrument_junction, instrument_kwargs,
    )

    sim = build_instrument_junction()
    sim._snap = snap
    expected, = sim.preflight().by_code(CODE)
    calls = []

    def runner(*args, **kwargs):
        calls.append(True)
        raise _ReachedRunner

    def forbidden(*args, **kwargs):
        pytest.fail("coax-MSL must not run the full preflight")

    monkeypatch.setattr("rfx.simulation.run", runner)
    monkeypatch.setattr(sim, "preflight", forbidden)
    kwargs = instrument_kwargs(n_steps=1)
    kwargs["skip_preflight"] = skip
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        if snap == "strict":
            with pytest.raises(ValueError, match="conductor sheet dimension") as exc:
                sim.compute_coax_msl_transition(**kwargs)
            assert str(expected) in str(exc.value)
            assert not calls
        else:
            with pytest.raises(_ReachedRunner):
                sim.compute_coax_msl_transition(**kwargs)
            assert calls == [True]
    sheet_notes = [w for w in emitted if "conductor sheet dimension" in str(w.message)]
    assert len(sheet_notes) == (snap == "declared")
    if sheet_notes:
        assert str(expected) in str(sheet_notes[0].message)


@pytest.mark.parametrize("error", ["context-build failed", "traced-mesh"])
def test_coax_msl_unavailable_context_advisory(monkeypatch, error):
    from types import SimpleNamespace
    from tests._coax_msl_instrument_fixture import (
        build_instrument_junction, instrument_kwargs,
    )
    from rfx.preflight.pec_geometry import _warn_campaign_statics_unavailable

    sim = build_instrument_junction()

    def forbidden():
        pytest.fail("unavailable context must not enumerate conductors")

    monkeypatch.setattr(sim, "_campaign_ctx", lambda: SimpleNamespace(
        error=error, interior_pec_entries=forbidden))
    monkeypatch.setattr("rfx.simulation.run", lambda *a, **k: (_ for _ in ()).throw(_ReachedRunner()))
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        _warn_campaign_statics_unavailable(warnings, error)
    kwargs = instrument_kwargs(n_steps=1)
    kwargs["skip_preflight"] = False
    with pytest.warns(UserWarning, match="could NOT run") as emitted:
        with pytest.raises(_ReachedRunner):
            sim.compute_coax_msl_transition(**kwargs)
    assert any(str(expected[0].message) in str(w.message) for w in emitted)


def test_coax_msl_preserves_nonpreflight_warning(monkeypatch):
    from tests._coax_msl_instrument_fixture import (
        build_instrument_junction, instrument_kwargs,
    )
    sim = build_instrument_junction()
    note = RuntimeWarning("ordinary diagnostic")

    def verdict(*args):
        warnings.warn_explicit(note, RuntimeWarning, "ordinary_origin.py", 42)

    monkeypatch.setattr("rfx.preflight.pec_geometry._warn_sheet_effective_size", verdict)
    monkeypatch.setattr("rfx.simulation.run", lambda *a, **k: (_ for _ in ()).throw(_ReachedRunner()))
    kwargs = instrument_kwargs(n_steps=1)
    kwargs["skip_preflight"] = False
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        with pytest.raises(_ReachedRunner):
            sim.compute_coax_msl_transition(**kwargs)
    ordinary, = [w for w in emitted if w.message is note]
    assert ordinary.category is RuntimeWarning
    assert (ordinary.filename, ordinary.lineno) == ("ordinary_origin.py", 42)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_run_preflight_warning_points_at_the_callers_line(entry):
    """The shared preflight gate must attribute the entry's advisory to the user's line, not to rfx."""
    import warnings
    sim = Simulation(domain=(0.02, 0.02, 0.02), dx=0.001, freq_max=10e9,
                     boundary="pec", snap="declared")
    sim.add_source((0.002, 0.002, 0.002), component="ez", amplitude_kind="current")
    sim.add_thin_conductor(Box((0.004, 0.004, 0.006), (0.014, 0.014, 0.006)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(sim, entry)(n_steps=1)
    hits = [w for w in caught if "preflight found" in str(w.message)]
    assert hits and all(w.filename == __file__ for w in hits), [
        (w.filename, w.lineno) for w in hits]
