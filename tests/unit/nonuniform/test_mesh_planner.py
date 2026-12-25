import json
import numpy as np
import pytest

from rfx import Box, MeshPlan, Simulation, auto_configure, plan_mesh, plan_simulation_mesh


def _geometry():
    return [(Box((0.0, 0.0, 0.0), (0.02, 0.01, 0.002)), "fr4")]


def _materials():
    return {"fr4": {"eps_r": 4.0, "sigma": 0.0}}


def _schema_keys(plan):
    payload = plan.to_dict()
    return {
        "top": set(payload),
        "cell_sizes": set(payload["cell_sizes"]),
        "memory": set(payload["memory"]),
    }


EXPECTED_TOP_KEYS = {
    "schema_version",
    "plan_source",
    "freq_range",
    "accuracy",
    "boundary",
    "cell_sizes",
    "grid_shape",
    "domain",
    "margin",
    "offset",
    "cfl",
    "absorber",
    "resolution_basis",
    "support_checks",
    "memory",
    "artifact_declarations",
    "warnings",
    "recommendation",
}
EXPECTED_CELL_SIZE_KEYS = {
    "nominal_dx",
    "dx",
    "dy",
    "dx_min",
    "dx_max",
    "dy_min",
    "dy_max",
    "dz_min",
    "dz_max",
    "profiles_present",
}
EXPECTED_MEMORY_KEYS = {
    "source",
    "cells",
    "uniform_fine_cells",
    "cell_savings_factor",
    "estimated_mb",
    "max_memory_mb",
    "ad_memory",
    "status",
}


def test_plan_mesh_reuses_auto_config_values():
    geometry = _geometry()
    materials = _materials()

    cfg = auto_configure(geometry, (1.0e9, 3.0e9), materials=materials, accuracy="draft")
    plan = plan_mesh(geometry, (1.0e9, 3.0e9), materials=materials, accuracy="draft")

    assert isinstance(plan, MeshPlan)
    assert plan.schema_version == "mesh-plan/v1"
    assert plan.grid_shape == cfg.grid_shape
    assert plan.domain == cfg.domain
    assert plan.cell_sizes["dx"] == cfg.dx
    assert plan.cfl["dt"] == cfg.dt
    assert plan.to_sim_config().grid_shape == cfg.grid_shape
    sim_kwargs = plan.to_sim_kwargs()
    cfg_kwargs = cfg.to_sim_kwargs()
    assert {k: v for k, v in sim_kwargs.items() if k != "dz_profile"} == {
        k: v for k, v in cfg_kwargs.items() if k != "dz_profile"
    }
    if "dz_profile" in cfg_kwargs:
        assert sim_kwargs["dz_profile"].tolist() == cfg_kwargs["dz_profile"].tolist()
    assert any(row["source"] == "auto_configure" for row in plan.resolution_basis)
    assert plan.plan_source == "auto_configure"
    assert plan.cell_sizes["nominal_dx"] == cfg.dx
    assert plan.cell_sizes["dx_min"] == cfg.dx
    assert plan.cell_sizes["dy_min"] == cfg.dx
    assert "clearance_checks" not in plan.to_dict()


def test_plan_mesh_json_markdown_and_artifact_declarations(tmp_path):
    plan = plan_mesh(
        _geometry(),
        (1.0e9, 3.0e9),
        materials=_materials(),
        accuracy="draft",
        artifact_root=tmp_path / "artifacts",
    )

    payload = json.loads(plan.to_json())
    assert payload["artifact_declarations"]["mesh_plan"]["path"].endswith("mesh_plan.json")
    assert payload["artifact_declarations"]["report"]["path"].endswith("report.md")
    assert payload["artifact_declarations"]["scene"] == {"path": None, "status": "not_claimed"}
    assert payload["artifact_declarations"]["replay"] == {"path": None, "status": "not_claimed"}
    assert "# Mesh Plan" in plan.to_markdown()
    assert "not_claimed" in plan.to_markdown()
    assert not (tmp_path / "artifacts").exists()


def test_plan_simulation_mesh_suppresses_preflight_output_and_captures_sparam_issue(capsys):
    """Only preflight's [PREFLIGHT] lines are the mesh-planning call's to suppress."""
    sim = Simulation(freq_max=3.0e9, domain=(0.03, 0.02, 0.01), boundary="pec", dx=0.005)

    plan = plan_simulation_mesh(sim, n_steps=4, sparameter_calculator="msl")

    assert "[PREFLIGHT]" not in capsys.readouterr().out
    sim.preflight()
    assert "[PREFLIGHT]" in capsys.readouterr().out, "nothing to suppress here"
    assert plan.accuracy is None
    assert plan.plan_source == "configured_simulation"
    assert plan.grid_shape == sim.mesh_intelligence_report().grid_shape
    assert any(row["source"] == "general_preflight" for row in plan.support_checks)
    assert any(
        row["source"] == "sparameter_preflight" and "No MSL ports" in row["message"]
        for row in plan.support_checks
    )
    payload = plan.to_dict()
    assert payload["freq_range"] == [None, 3.0e9]
    assert payload["margin"] is None
    assert "clearance_checks" not in payload
    assert payload["warnings"] == []
    assert payload["memory"]["estimated_mb"] is None
    assert payload["memory"]["ad_memory"] is not None
    assert all(row["message"] not in payload["warnings"] for row in payload["support_checks"])


def test_waveguide_plan_files_the_e_plane_note_as_info_not_warn():
    """A healthy two-port guide must not show a "warn" row for a record.

    The waveguide setup audits always report the known E-plane offset, and
    _support_rows used to key row status on the "ERROR:" text prefix alone, so
    every waveguide mesh plan showed it as something to fix. Severity-aware
    rows file it as ``status="info"``, a state this schema already uses.
    """
    from tests import _waveguide_chain_battery_fixture as F

    sim = F.build_simulation("thru", F.DX_LADDER[0])
    plan = plan_simulation_mesh(sim, n_steps=4, sparameter_calculator="waveguide")
    rows = [r for r in plan.support_checks
            if r["source"] == "sparameter_preflight"]
    assert rows
    info_rows = [r for r in rows if "mirror audit" in r["message"]]
    assert info_rows and all(r["status"] == "info" for r in info_rows), rows
    assert any(r["status"] == "warn" and "T/tau_far" in r["message"]
               for r in rows), rows
    assert not any(r["status"] == "fail" for r in rows), rows


def test_plan_simulation_mesh_propagates_unexpected_sparam_errors(monkeypatch):
    sim = Simulation(freq_max=3.0e9, domain=(0.03, 0.02, 0.01), boundary="pec", dx=0.005)

    def broken_preflight_sparameters(*args, **kwargs):
        raise RuntimeError("unexpected defect")

    monkeypatch.setattr(sim, "preflight_sparameters", broken_preflight_sparameters)

    with pytest.raises(RuntimeError, match="unexpected defect"):
        plan_simulation_mesh(sim, n_steps=4, sparameter_calculator="msl")




def test_plan_mesh_and_simulation_plan_share_schema_keys():
    geometry_plan = plan_mesh(
        _geometry(),
        (1.0e9, 3.0e9),
        materials=_materials(),
        accuracy="draft",
    )
    sim = Simulation(freq_max=3.0e9, domain=(0.03, 0.02, 0.01), boundary="pec", dx=0.005)
    simulation_plan = plan_simulation_mesh(sim, n_steps=4)

    assert _schema_keys(geometry_plan) == {
        "top": EXPECTED_TOP_KEYS,
        "cell_sizes": EXPECTED_CELL_SIZE_KEYS,
        "memory": EXPECTED_MEMORY_KEYS,
    }
    assert _schema_keys(simulation_plan) == {
        "top": EXPECTED_TOP_KEYS,
        "cell_sizes": EXPECTED_CELL_SIZE_KEYS,
        "memory": EXPECTED_MEMORY_KEYS,
    }
    assert geometry_plan.to_dict()["freq_range"] == [1.0e9, 3.0e9]
    assert simulation_plan.to_dict()["freq_range"] == [None, 3.0e9]
    assert geometry_plan.margin is not None
    assert simulation_plan.margin is None
    assert simulation_plan.warnings == ()


def test_plan_simulation_mesh_reports_nonuniform_extrema_and_limiting_axis():
    """The z domain length is the sum of the dz_profile cells, so the solved z domain equals the declared one."""
    sim = Simulation(
        freq_max=3.0e9,
        domain=(0.0, 0.0, sum([0.0015, 0.0025, 0.0035])),
        boundary="pec",
        dx=0.005,
        dx_profile=np.array([0.005, 0.001, 0.002, 0.003, 0.005]),
        dy_profile=np.array([0.005, 0.002, 0.004, 0.005]),
        dz_profile=np.array([0.0015, 0.0025, 0.0035]),
    )

    plan = plan_simulation_mesh(sim, n_steps=4)

    assert plan.cell_sizes["nominal_dx"] == 0.005
    assert plan.cell_sizes["dx"] == 0.005
    assert plan.cell_sizes["dy"] == 0.005
    assert plan.cell_sizes["dx_min"] == 0.001
    assert plan.cell_sizes["dx_max"] == 0.005
    assert plan.cell_sizes["dy_min"] == 0.002
    assert plan.cell_sizes["dy_max"] == 0.005
    assert plan.cell_sizes["dz_min"] == 0.0015
    assert plan.cell_sizes["dz_max"] == 0.0035
    assert plan.cell_sizes["profiles_present"] == {"x": True, "y": True, "z": True}
    assert plan.cfl["limiting_axis"] == "x"
def test_simulation_plan_mesh_method_matches_function():
    sim = Simulation(freq_max=3.0e9, domain=(0.03, 0.02, 0.01), boundary="pec", dx=0.005)

    method_plan = sim.plan_mesh(n_steps=4)
    function_plan = plan_simulation_mesh(sim, n_steps=4)

    assert method_plan.to_dict() == function_plan.to_dict()
    assert method_plan.memory["source"] == "Simulation.mesh_intelligence_report"


def test_simulation_planner_refuses_profiles_the_solver_cannot_build():
    """The domain lengths written as 1 * .005 are whole numbers of cells of dx, so the solved lengths equal the declared ones."""
    sim = Simulation(freq_max=3e9, domain=(.006, 1 * .005, 1 * .005),  boundary="pec",
                     dx=.005, dx_profile=np.array([.001, .002, .003]))
    with pytest.raises(ValueError, match=r"dx_profile\[0\].*boundary"):
        plan_simulation_mesh(sim, n_steps=4)


def _absorber_widths(grid):
    expected = {}
    for face in grid.boundary_depths:
        axis, side = face.name.split("_")
        cells = np.asarray(grid.cells(axis))
        n = face.realized
        pad = cells[:n] if side == "lo" else cells[-1-n:-1]
        expected[face.name] = float(pad.sum())
    return expected


def test_graded_absorber_report_uses_both_endpoint_cells_and_face_depths():
    h = 1e-3
    z = np.r_[.5, .5, .5, .5, .6, .8, np.ones(8), .8, .6, .5, .5, .5, .5] * h
    sim = Simulation(freq_max=10e9, domain=(12*h, 12*h, z.sum()), dx=h,
                     dz_profile=z, snap="declared")
    plan = plan_simulation_mesh(sim)
    assert plan.absorber["physical_thickness"]["z"] == pytest.approx(.008)
    assert plan.absorber["physical_thickness_by_face"] == pytest.approx(
        _absorber_widths(sim.freeze_mesh()), abs=1e-12)

    z = z.copy()
    z[-4:] = .75 * h
    boundary = {
        "x": "pec",
        "y": {"lo": "pmc", "hi": "cpml", "hi_thickness": 10},
        "z": {"lo": "cpml", "hi": "cpml", "lo_thickness": 12, "hi_thickness": 6},
    }
    sim = Simulation(freq_max=10e9, domain=(12*h, 12*h, z.sum()), dx=h,
                     dz_profile=z, boundary=boundary, snap="declared")
    absorber = json.loads(sim.plan_mesh().to_json())["absorber"]
    assert absorber["physical_thickness_by_face"] == pytest.approx(
        _absorber_widths(sim.freeze_mesh()), abs=1e-12)
    assert absorber["physical_thickness"] == pytest.approx(
        {"x": 0., "y": .010, "z": .0045}, abs=1e-12)
    assert set(absorber["disabled_faces"]) == {"x_lo", "x_hi", "y_lo"}


@pytest.mark.parametrize("boundary", ["cpml", "pec"])
def test_geometry_plan_absorber_matches_constructed_pad(boundary):
    plan = plan_mesh(_geometry(), (1e9, 3e9), materials=_materials(), boundary=boundary,
                     dx_override=.001, margin_override=0.)
    grid = Simulation(**plan.to_sim_kwargs(), snap="declared").freeze_mesh()
    assert plan.absorber["physical_thickness_by_face"] == pytest.approx(
        _absorber_widths(grid), abs=1e-12)
