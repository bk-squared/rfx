"""Source admission and realized transverse CPML advisory contracts."""

import inspect
import textwrap
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary
from rfx.preflight import mesh, sources
from rfx.preflight._not_judged import preflight_scope


NO_SOURCES = (
    "No sources, ports, TFSF, or waveguide/Floquet/MSL ports configured. "
    "Simulation will produce zero fields."
)


def coax_scene():
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .040), dx=.0005,
                     boundary="cpml", cpml_layers=4, snap="declared")
    sim.add_coaxial_port((.006, .006, .002), face="top", pin_length=0)
    return sim


def assert_coax_source():
    sim = coax_scene()
    assert sim._coaxial_ports
    assert not sim._ports and sim._tfsf is None
    assert not sim._waveguide_ports and not sim._floquet_ports and not sim._msl_ports
    assert not sim.preflight().by_code("no_sources")


def test_coax_only_is_a_source():
    assert_coax_source()


def test_sourceless_warning_stays_identical():
    sim = Simulation(freq_max=10e9, domain=(.012,) * 3, dx=.001, boundary="pec")
    findings = sim.preflight().by_code("no_sources")
    assert len(findings) == 1
    assert str(findings[0]) == NO_SOURCES


def mutated(function, old, new):
    """Compile an isolated function copy, leaving module and disk sources intact."""
    source = textwrap.dedent(inspect.getsource(function))
    assert source.count(old) == 1
    namespace = dict(function.__globals__)
    exec(compile(source.replace(old, new), "<preflight-mutation>", "exec"), namespace)
    return namespace[function.__name__]


def test_coax_contract_kills_omitted_port_mutation(monkeypatch):
    mutant = mutated(sources._validate_cfg_no_sources,
                     "        and not self._coaxial_ports\n", "")
    monkeypatch.setattr(Simulation, "_validate_cfg_no_sources", mutant)
    with pytest.raises(AssertionError):
        assert_coax_source()


def cpml_scene(z_thickness, *, graded=False, pec_xy=False):
    xy = "pec" if pec_xy else Boundary(lo="cpml", hi="cpml",
                                       lo_thickness=4, hi_thickness=4)
    z_cell = z_thickness / 16
    profile = np.array([z_cell] * 16 + [.0005] * 16 + [z_cell] * 16)
    profiles = {}
    if graded:
        profiles = {"dx_profile": np.array([.00025] * 4 + [.0005] * 40 + [.00025] * 4),
                    "dy_profile": np.array([.000125] * 4 + [.0005] * 40 + [.000125] * 4)}
    return Simulation(freq_max=10e9,
                      domain=(.022 if graded else .024, .021 if graded else .024,
                              float(sum(profile))),
                      dx=.0005, cpml_layers=16, boundary={"x": xy, "y": xy, "z": "cpml"},
                      dz_profile=profile, **profiles)


def thin_findings(sim):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim._validate_cfg_nonuniform_limitations(warnings, .008)
    return [item.message for item in caught
            if getattr(item.message, "code", None) == "nonuniform_cpml_thin"]


def assert_realized_xy(z_thickness):
    sim = cpml_scene(z_thickness)
    assert sim._preflight_face_layers() == {
        "x_lo": 4, "x_hi": 4, "y_lo": 4, "y_hi": 4, "z_lo": 16, "z_hi": 16,
    }
    findings = thin_findings(sim)
    if z_thickness == .001:
        assert not findings
    else:
        assert len(findings) == 1
        assert "xy-thickness 2.0mm." in str(findings[0])
        assert "xy-thickness 8.0mm." not in str(findings[0])


@pytest.mark.parametrize("z_thickness", [.001, .0004])
def test_per_face_xy_uses_four_layers_instead_of_budget(z_thickness):
    assert_realized_xy(z_thickness)


@pytest.mark.parametrize("z_thickness", [.001, .0004])
def test_public_preflight_uses_realized_xy(z_thickness):
    findings = cpml_scene(z_thickness).preflight().by_code("nonuniform_cpml_thin")
    assert len(findings) == (0 if z_thickness == .001 else 1)
    if findings:
        assert "xy-thickness 2.0mm." in str(findings[0])


def test_graded_xy_uses_largest_realized_face():
    assert not thin_findings(cpml_scene(.0004, graded=True))
    findings = thin_findings(cpml_scene(.0002, graded=True))
    assert len(findings) == 1
    assert "xy-thickness 1.0mm." in str(findings[0])


def test_all_pec_xy_has_no_transverse_cpml_comparison():
    assert not thin_findings(cpml_scene(.0004, pec_xy=True))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_traced_active_profile_is_not_judged(axis):
    observed = []

    def objective(profile):
        sim = cpml_scene(.0004)
        setattr(sim, f"_d{axis}_profile", profile)
        with warnings.catch_warnings(record=True) as caught, preflight_scope(sim):
            warnings.simplefilter("always")
            sim._validate_cfg_nonuniform_limitations(warnings, .008)
        observed.extend(item.message for item in caught)
        return profile

    jax.make_jaxpr(objective)(jnp.full(48, .0005))
    assert len(observed) == 1
    assert observed[0].code == "not_judged_traced"
    assert "_validate_cfg_nonuniform_limitations" in str(observed[0])


@pytest.mark.parametrize("z_thickness", [.001, .0004])
def test_xy_contract_kills_budget_mutation(monkeypatch, z_thickness):
    mutant = mutated(mesh._validate_cfg_nonuniform_limitations,
                     "cpml_xy_thick = max(_xy_thicks, default=0.0)",
                     "cpml_xy_thick = cpml_thickness")
    monkeypatch.setattr(Simulation, "_validate_cfg_nonuniform_limitations", mutant)
    with pytest.raises(AssertionError):
        assert_realized_xy(z_thickness)
