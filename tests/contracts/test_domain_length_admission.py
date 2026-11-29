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
@pytest.mark.parametrize("kind", ("cpml", "pec", "periodic"))
@pytest.mark.parametrize("entry", ("run", "forward"))
def test_domain_admission_by_boundary_and_profile(path, profiled, kind, entry, monkeypatch):
    """An 11 mm profile or ceil span cannot silently replace 10.3 mm.

    Walls round to 10 mm instead; both independent differences exceed 1 %.
    An unprofiled periodic x needs a dividing spacing. Distributed paths
    refuse periodic boundaries before preparation; invalid geometry is
    refused before an unsupported forward refinement can be reached.
    """
    from rfx.model import realization_verdict as verdict

    seen = []
    original = verdict.judge_realization

    def observe(table, snap):
        seen.append(table)
        return original(table, snap)

    monkeypatch.setattr(verdict, "judge_realization", observe)
    sim = scene(path, kind, profiled)
    if kind == "periodic" and path.startswith("distributed"):
        pattern = "periodic / Bloch boundaries are not supported"
    elif kind == "periodic" and not profiled:
        pattern = "common dx dividing"
    elif kind == "pec" and not profiled:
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
def test_absorber_preflight_and_declared_warning(axis):
    """Standalone diagnostics and accepted declarations share the domain row."""
    sim = scene("uniform", "cpml", False, axis=axis)
    report = sim.preflight(check_ntff=False, check_resolution=False)
    assert any(f.loc == "domain" and f.severity == "error" for f in report)
    sim = scene("uniform", "cpml", False, snap="declared", axis=axis)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = execute(sim, "uniform", "run")
    table = result.realized_geometry.realization_table
    row = table.row("domain").axes["xyz".index(axis)]
    assert row.realized_span_m == pytest.approx(.011)
    assert row.miss_percent == pytest.approx(700 / 103)
    assert table.early_domain_axes == set()
    assert any(f.loc == "domain" and f.severity == "warning" for f in table.findings)
    assert any(getattr(w.message, "loc", None) == "domain" for w in caught)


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
