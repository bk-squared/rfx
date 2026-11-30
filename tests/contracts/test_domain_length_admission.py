"""Only an actual early comparison can own a domain axis's admission."""
import warnings

import jax
import numpy as np
import pytest

from rfx import Simulation


PATHS = (
    ("uniform", False),
    ("graded", False),
    ("graded", True),
    ("distributed_v2", False),
    ("distributed_nu", False),
    ("distributed_nu", True),
    ("subgridded", False),
)


def scene(path, kind, profiled, *, snap="strict", axis="x", length=.0103):
    domain = [.010] * 3
    domain["xyz".index(axis)] = length
    options = {"snap": snap}
    if path in ("graded", "distributed_nu") or profiled:
        options["dz_profile"] = np.full(10, .001)
    if profiled:
        options["dx_profile"] = np.full(11, .001)
    boundary = {"x": kind, "y": "cpml", "z": "cpml"}
    sim = Simulation(1e9, domain, dx=.001, boundary=boundary, cpml_layers=2, **options)
    if path == "subgridded":
        sim.add_refinement(z_range=(.002, .008), ratio=2, validation="research")
    return sim


def execute(sim, path, entry):
    options = dict(n_steps=1, skip_preflight=True)
    if path.startswith("distributed"):
        options["devices"] = jax.devices("cpu")[:2]
        assert len(options["devices"]) == 2
        if entry == "forward":
            options["distributed"] = True
    if entry == "run":
        options["compute_s_params"] = False
    return getattr(sim, entry)(**options)


@pytest.mark.parametrize("path,profiled", PATHS)
@pytest.mark.parametrize("kind", ("cpml", "pec", "pmc", "periodic"))
@pytest.mark.parametrize("entry", ("run", "forward"))
def test_domain_admission_by_boundary_and_profile(path, profiled, kind, entry, monkeypatch):
    """Unprofiled absorbers report rounding; existing wall/profile checks remain.

    Eleven versus 10.3 mm misses by 700/103 percent. Walls round to 10 mm;
    an explicit unprofiled periodic x requires dividing spacing earlier.
    """
    from rfx.model import realization_verdict as verdict

    seen = []
    original = verdict.judge_realization

    def observe(table, snap):
        seen.append(table)
        return original(table, snap)

    monkeypatch.setattr(verdict, "judge_realization", observe)
    sim = scene(path, kind, profiled)
    if kind == "cpml" and not profiled:
        if path == "subgridded":
            with pytest.raises((ValueError, NotImplementedError), match="CPML|refinement"):
                execute(sim, path, entry)
            return
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = execute(sim, path, entry)
        table = result.realized_geometry.realization_table
        findings = [f for f in table.findings if f.loc == "domain"]
        assert len(findings) == 1
        assert findings[0].severity == "info"
        assert table.row("domain").axes[0].miss_percent == pytest.approx(700 / 103)
        return
    if kind == "periodic" and path.startswith("distributed"):
        pattern = "periodic / Bloch boundaries are not supported"
    elif kind == "periodic" and not profiled:
        pattern = "common dx dividing"
    elif kind in ("pec", "pmc") and not profiled:
        pattern = "wall axis 'x'"
    else:
        pattern = "realization domain"
    with pytest.raises(ValueError, match=pattern):
        execute(sim, path, entry)
    if pattern == "realization domain":
        table = next(t for t in seen if any(f.loc == "domain" for f in t.findings))
        x = table.row("domain").axes[0]
        assert x.declared_span_m == pytest.approx(.0103)
        assert x.realized_span_m == pytest.approx(.011)
        assert x.miss_percent == pytest.approx(700 / 103)
        assert "x" not in table.early_domain_axes
        assert any(f.loc == "domain" and f.severity == "error" for f in table.findings)


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("snap", ("strict", "declared"))
def test_absorber_preflight_information_once(axis, snap):
    """Rounding is one information item, including repeated admission."""
    sim = scene("uniform", "cpml", False, axis=axis, snap=snap)
    report = sim.preflight(check_ntff=False, check_resolution=False)
    findings = [f for f in report if f.loc == "domain"]
    assert len(findings) == 1
    assert findings[0].severity == "info"
    assert f"{axis}: declared 0.0103 m, realized 0.011 m (11 cells" in findings[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = execute(sim, "uniform", "run")
    table = result.realized_geometry.realization_table
    row = table.row("domain").axes["xyz".index(axis)]
    assert row.realized_span_m == pytest.approx(.011)
    assert row.miss_percent == pytest.approx(700 / 103)
    assert table.early_domain_axes == set()
    findings = [f for f in table.findings if f.loc == "domain"]
    assert len(findings) == 1
    assert findings[0].severity == "info"
    assert [w for w in caught if getattr(w.message, "loc", None) == "domain"] == []


@pytest.mark.parametrize("entry", ("preflight", "run", "forward"))
@pytest.mark.parametrize("snap", ("strict", "declared"))
@pytest.mark.parametrize("kind", ("normal", "bloch", "methodB"))
def test_solved_period_refused_with_lengths_cells_and_remedy(entry, snap, kind):
    """Actual TF/SF wrapping owns the period despite nominal CPML faces."""
    sim = Simulation(30e9, (.024, .0183, .0143), dx=.001,
                     cpml_layers=4, snap=snap)
    sim.add_tfsf_source(f0=15e9, bandwidth=.15, margin=3,
                        angle_deg=20 if kind != "normal" else 0,
                        method="methodB" if kind == "methodB" else "bloch")
    if entry == "preflight":
        report = sim.preflight(check_ntff=False, check_resolution=False)
        errors = [f for f in report if f.loc == "domain" and f.severity == "error"]
        assert len(errors) == 1
        message = str(errors[0])
    else:
        with pytest.raises(ValueError, match="realization domain") as error:
            execute(sim, "uniform", entry)
        message = str(error.value)
    assert "declared 14.3 cells (0.0143 m)" in message
    assert "realized 15 cells (0.015 m)" in message
    assert "whole number of cells" in message
    assert "spacing profile" not in message
    if entry != "preflight":
        assert 'snap="declared"' not in message
    if kind != "methodB":
        assert "declared 18.3 cells (0.0183 m)" in message
        assert "realized 19 cells (0.019 m)" in message


@pytest.mark.parametrize("period_refusal", (False, True))
@pytest.mark.parametrize("code", ("realization", "sheet_effective_size"))
def test_realization_gate_hint_keeps_declared_unless_a_period_is_refused(code, period_refusal):
    """Edge/sheet errors retain declared advice; a mixed period error vetoes it."""
    from rfx.preflight._common import PreflightIssue
    from rfx.preflight._impl import run_preflight_gate

    issues = [PreflightIssue("edge or sheet size mismatch", severity="error", code=code,
                             loc="Box[0]", source="judge_realization")]
    if period_refusal:
        sim = Simulation(30e9, (.024, .0183, .0143), dx=.001, cpml_layers=4)
        sim.add_tfsf_source(f0=15e9, bandwidth=.15, margin=3)
        report = sim.preflight(check_ntff=False, check_resolution=False)
        period, = [i for i in report if i.severity == "error" and i.loc == "domain"]
        issues.append(period)
    with pytest.raises(ValueError) as error:
        run_preflight_gate(issues, "hint contract")
    message = str(error.value)
    assert "skip_preflight=True does not bypass a realization refusal" in message
    assert ('snap="declared"' in message) is (not period_refusal)
    assert "apply the remedy in the message" in message


def test_absorber_information_obeys_strict_preflight_contract():
    """Strict lists every finding; non-strict retains information silently."""
    sim = scene("uniform", "cpml", False)
    sim.add_port((.004, .004, .004), "ez")
    sim.add_probe((.007, .004, .004), "ez")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = sim.preflight(check_ntff=False, check_resolution=False)
    finding, = [item for item in report if item.loc == "domain"]
    assert finding.severity == "info"
    assert caught == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="preflight \\(strict\\) found") as error:
            sim.preflight(strict=True, check_ntff=False, check_resolution=False)
    assert str(finding) in str(error.value)
    assert "declared 0.0103 m, realized 0.011 m (11 cells" in str(error.value)
    info, = [item for item in error.value.diagnostics if item.subject == "domain"]
    assert info.severity == "info"
    assert caught == []


@pytest.mark.parametrize("path,profiled", PATHS)
def test_matching_absorber_domain_remains_admitted(path, profiled):
    """Exact domains pass admission; subgrids still refuse absorbers."""
    sim = scene(path, "cpml", profiled, length=.011 if profiled else .010)
    if path == "subgridded":
        with pytest.raises(ValueError, match="CPML absorber is not carried"):
            execute(sim, path, "run")
        sim = Simulation(1e9, (.010,) * 3, dx=.001, boundary="pec", cpml_layers=0)
        sim.add_refinement(z_range=(.002, .008), ratio=2, validation="research")
    result = execute(sim, path, "run")
    table = result.realized_geometry.realization_table
    assert not [f for f in table.findings if f.loc == "domain"]


def test_early_wall_axes_are_actual_grid_owned_comparisons():
    """A passing early wall comparison is recorded, not inferred from profiles."""
    from rfx.boundaries.features import judge_wall_axes
    from rfx.model.realization_integrals import quantities

    sim = Simulation(1e9, (.010,) * 3, dx=.001, boundary="pec")
    grid = sim._build_grid()
    assert quantities(grid)["early_domain_axes"] == set("xyz")
    sim._dx_profile = np.full(10, .001)
    judge_wall_axes(sim, grid)
    assert quantities(grid)["early_domain_axes"] == set("yz")


@pytest.mark.parametrize("path", ("uniform", "distributed_v2", "subgridded"))
def test_profiled_uniform_paths_are_not_reachable(path):
    """Profiles select graded dispatch; refinement there is already refused."""
    sim = scene(path, "cpml", True)
    assert sim._uses_nonuniform_mesh
    if path == "subgridded":
        with pytest.raises(NotImplementedError, match="refinement.*non-uniform"):
            execute(sim, path, "run")


@pytest.mark.parametrize("path", ("uniform", "graded", "distributed_v2", "distributed_nu", "subgridded"))
def test_early_wall_admission_is_retained_without_domain_warning(path):
    """An already judged wall keeps its early warning on every solve path."""
    sim = scene(path, "pec", False, snap="declared")
    if path == "subgridded":
        sim = Simulation(1e9, (.0103, .010, .010), dx=.001,
                         boundary="pec", cpml_layers=0, snap="declared")
        sim.add_refinement(z_range=(.002, .008), ratio=2, validation="research")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = sim.preflight(check_ntff=False, check_resolution=False)
        result = execute(sim, path, "run")
    assert any(f.code == "wall_axis_off_node" and f.loc == "x" for f in report)
    assert not [f for f in report if f.loc == "domain"]
    table = result.realized_geometry.realization_table
    assert "x" in table.early_domain_axes
    row = table.row("domain").axes[0]
    assert row.declared_span_m == pytest.approx(.0103)
    assert row.realized_span_m == pytest.approx(.010)
    assert row.miss_percent == pytest.approx(-300 / 103)
    assert any(f.code == "wall_axis_off_node" and f.loc == "x" for f in table.findings)
    assert not [f for f in table.findings if f.loc == "domain"]
    assert not [w for w in caught if getattr(w.message, "loc", None) == "domain"]


@pytest.mark.parametrize("lane", ("forward", "run_s_params", "topology", "mixed_materials_forward",
                                  "lumped_wire_s_matrix_scan", "uniform_materials_run"))
def test_absorber_information_on_materials_and_scan_paths(lane, monkeypatch):
    """Every admission hand-off reports the same independent domain miss."""
    from tests.contracts.test_realization_domain_every_pass import (
        mixed_materials_forward, uniform_materials_run,
    )
    from rfx.model import realization_verdict as verdict
    from rfx.topology import TopologyDesignRegion, topology_optimize
    import jax.numpy as jnp
    import sys

    tables = []
    judge = verdict.judge_realization

    def observe(table, snap):
        tables.append(table)
        return judge(table, snap)

    monkeypatch.setattr(verdict, "judge_realization", observe)
    monkeypatch.setitem(sys.modules, "optax", None)
    sim = Simulation(5e9, (.0103,) * 3, dx=.001, cpml_layers=2)
    sim.add_port((.003, .005, .005), "ez")
    sim.add_probe((.007, .005, .005), "ez")
    with jax.default_device(jax.devices("cpu")[0]), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if lane == "forward":
            result = sim.forward(n_steps=2, checkpoint=False)
        elif lane == "run_s_params":
            result = sim.run(compute_s_params=True, s_param_freqs=[2.5e9],
                             n_steps=2, s_param_n_steps=3)
        elif lane == "topology":
            region = TopologyDesignRegion(corner_lo=(.006,) * 3, corner_hi=(.009,) * 3,
                                          material_bg="air", material_fg="fr4")
            result = topology_optimize(sim, region, lambda run: -jnp.sum(run.time_series ** 2),
                                       n_iterations=1, beta_schedule=[(0, 1.)], verbose=False)
        elif lane == "mixed_materials_forward":
            result = mixed_materials_forward(sim)
        elif lane == "lumped_wire_s_matrix_scan":
            from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
            result = compute_lumped_wire_s_matrix_via_scan(sim, [2.5e9], n_steps=2)
        else:
            result = uniform_materials_run(sim)
    assert result is not None
    judged = {id(table): table for table in tables if "domain" in table.judged}
    assert judged
    for table in judged.values():
        findings = [f for f in table.findings if f.loc == "domain"]
        assert len(findings) == 1
        assert findings[0].severity == "info"
        assert [a.miss_percent for a in table.row("domain").axes] == pytest.approx([700 / 103] * 3)
