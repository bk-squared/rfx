"""Regression tests for the config-driven loader / CLI.

The core gate is *construction equivalence*: a Simulation built from a YAML
config must match one built by calling the builder API directly with the
same parameters (same domain, grid shape, material/port/probe counts, and
material values). Construction equivalence is fast and deterministic; a full
FDTD run is gated behind ``@pytest.mark.slow``.
The ground and signal trace are foil, so they are declared as sheets on the two substrate faces.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from tests._realized_geometry import (
    assert_sheet_planes, assert_wall_planes, realized)
from rfx.config import (
    execution_to_run_kwargs,
    run_and_save,
    shape_from_config,
    simulation_from_dict,
    simulation_from_yaml,
    waveform_from_config,
)
from rfx.config._waveforms import WAVEFORM_REGISTRY

_CFG = {
    "frequency": {"freq_max": 12e9},
    "domain": {"x": 0.020, "y": 0.012, "z": 0.006},
    "boundary": "cpml",
    "cpml_layers": 8,
    "dx": 0.0005,
    "materials": {"fr4": {"eps_r": 4.4, "sigma": 0.02}},
    "geometry": [
        {"shape": "box",
         "bounds": [[0.0, 0.0, 0.002], [0.020, 0.012, 0.002]],
         "material": "pec"},
        {"shape": "box",
         "bounds": [[0.0, 0.0, 0.002], [0.020, 0.012, 0.003]],
         "material": "fr4"},
        {"shape": "box",
         "bounds": [[0.006, 0.0055, 0.003], [0.014, 0.0065, 0.003]],
         "material": "pec"},
    ],
    "sources": [
        {"type": "port", "position": [0.006, 0.006, 0.002], "component": "ez",
         "impedance": 50.0, "extent": 0.001,
         "waveform": {"type": "gaussian_pulse", "f0": 6e9,
                      "bandwidth": 0.9, "amplitude": 1.0}},
        {"type": "port", "position": [0.014, 0.006, 0.002], "component": "ez",
         "impedance": 50.0, "extent": 0.001, "excite": False},
    ],
    "probes": [{"position": [0.010, 0.006, 0.0025], "component": "ez"}],
    "execution": {
        "n_steps": 1200, "compute_s_params": True,
        "s_param_freq_start": 2e9, "s_param_freq_end": 10e9,
        "s_param_n_freqs": 81, "s_param_n_steps": 1200,
    },
}


def _build_direct(*, snap="strict") -> Simulation:
    """Build the equivalent Simulation via the builder API directly."""
    sim = Simulation(snap=snap,
        freq_max=12e9,
        domain=(0.020, 0.012, 0.006),
        boundary="cpml",
        cpml_layers=8,
        dx=0.0005,
    )
    sim.add_material("fr4", eps_r=4.4, sigma=0.02)
    sim.add(Box((0.0, 0.0, 0.002), (0.020, 0.012, 0.002)), material="pec")
    sim.add(Box((0.0, 0.0, 0.002), (0.020, 0.012, 0.003)), material="fr4")
    sim.add(Box((0.006, 0.0055, 0.003), (0.014, 0.0065, 0.003)), material="pec")
    sim.add_port(
        (0.006, 0.006, 0.002), "ez", impedance=50.0, extent=0.001,
        waveform=GaussianPulse(f0=6e9, bandwidth=0.9, amplitude=1.0),
    )
    sim.add_port(
        (0.014, 0.006, 0.002), "ez", impedance=50.0, extent=0.001, excite=False,
    )
    sim.add_probe((0.010, 0.006, 0.0025), "ez")
    return sim




@pytest.mark.parametrize("snap", ["strict", "declared"])
def test_config_carries_snap_to_record_and_preflight(snap, tmp_path):
    """#1138: config acceptance changes severity, not the solved sheet."""
    import yaml

    path = tmp_path / "sheet-snap.yaml"
    path.write_text(yaml.safe_dump({**_CFG, "snap": snap}))
    sim = simulation_from_yaml(path)
    strict = simulation_from_dict(_CFG)
    record = sim.realized_geometry()
    assert record.snap == snap
    findings = sim.preflight().by_code("sheet_effective_size")
    assert findings
    assert {finding.severity for finding in findings} == {
        "warning" if snap == "declared" else "error"
    }
    assert [entity.axes for entity in record.entities] == [
        entity.axes for entity in strict.realized_geometry().entities
    ]


def test_config_rejects_invalid_snap():
    with pytest.raises(ValueError, match="snap"):
        simulation_from_dict({**_CFG, "snap": "silent"})


def test_dict_vs_direct_equivalence():
    sim_cfg = simulation_from_dict(_CFG)
    sim_dir = _build_direct()

    assert sim_cfg._freq_max == sim_dir._freq_max
    assert sim_cfg._domain == sim_dir._domain
    assert sim_cfg._boundary == sim_dir._boundary
    assert sim_cfg._cpml_layers == sim_dir._cpml_layers
    assert sim_cfg._dx == sim_dir._dx

    assert set(sim_cfg._materials) == set(sim_dir._materials)
    assert len(sim_cfg._geometry) == len(sim_dir._geometry)
    assert len(sim_cfg._ports) == len(sim_dir._ports)
    assert len(sim_cfg._probes) == len(sim_dir._probes)

    for name in sim_dir._materials:
        m_cfg, m_dir = sim_cfg._materials[name], sim_dir._materials[name]
        assert m_cfg.eps_r == m_dir.eps_r
        assert m_cfg.sigma == m_dir.sigma
        assert m_cfg.mu_r == m_dir.mu_r

    for g_cfg, g_dir in zip(sim_cfg._geometry, sim_dir._geometry):
        assert g_cfg.material_name == g_dir.material_name
        assert g_cfg.shape.bounding_box() == g_dir.shape.bounding_box()

    for p_cfg, p_dir in zip(sim_cfg._ports, sim_dir._ports):
        assert p_cfg.position == p_dir.position
        assert p_cfg.component == p_dir.component
        assert p_cfg.impedance == p_dir.impedance
        assert p_cfg.extent == p_dir.extent
        assert p_cfg.excite == p_dir.excite

    assert sim_cfg._build_grid().shape == sim_dir._build_grid().shape

    for sim, who in ((sim_cfg, "from the config"), (sim_dir, "direct")):
        assert realized(sim).pec_mask is None, (
            f"{who}: foil declared as a sheet owns no cell")
        assert_sheet_planes(sim, 2, expected_m=(0.002, 0.003), what=who)
        assert_wall_planes(sim, 2, expected_m=(0.002, 0.003), what=who)


def _radius_builds(tmp_path, radius):
    """Build the same small wire declaration through YAML and add_port."""
    import yaml

    cfg = {
        "frequency": {"freq_max": 12e9},
        "domain": [0.006, 0.006, 0.006],
        "boundary": "pec",
        "dx": 0.0005,
        "sources": [{
            "type": "port", "position": [0.003, 0.003, 0.002],
            "component": "ez", "impedance": 50.0, "extent": 0.001,
            "radius": radius, "excite": False,
        }],
    }
    path = tmp_path / "wire-radius.yaml"
    path.write_text(yaml.safe_dump(cfg))
    direct = Simulation(
        freq_max=12e9, domain=(0.006, 0.006, 0.006),
        boundary="pec", dx=0.0005,
    )
    direct.add_port(
        (0.003, 0.003, 0.002), "ez", impedance=50.0, extent=0.001,
        radius=radius, excite=False,
    )
    return simulation_from_yaml(path), direct


def test_config_radius_declaration_matches_direct(tmp_path):
    configured, direct = _radius_builds(tmp_path, 1.0e-4)
    assert configured._ports == direct._ports


def test_config_radius_bound_matches_direct(tmp_path):
    configured, direct = _radius_builds(tmp_path, 1.25e-4)
    for sim in (configured, direct):
        grid = sim._build_grid()
        assert max(grid.shape) <= 24
        assert grid.dx == pytest.approx(0.0005)
    with pytest.raises(ValueError, match="wire-port radius/d") as expected:
        direct.forward(n_steps=1, skip_preflight=True)
    actual = None
    try:
        configured.forward(n_steps=1, skip_preflight=True)
    except Exception as exc:
        actual = exc
    assert type(actual) is type(expected.value)
    assert str(actual) == str(expected.value)


def test_yaml_matches_dict(tmp_path):
    import yaml

    yaml_path = tmp_path / "sim.yaml"
    yaml_path.write_text(yaml.safe_dump(_CFG))
    sim_yaml = simulation_from_yaml(yaml_path)
    sim_dict = simulation_from_dict(_CFG)

    assert sim_yaml._domain == sim_dict._domain
    assert sim_yaml._build_grid().shape == sim_dict._build_grid().shape
    assert len(sim_yaml._ports) == len(sim_dict._ports)
    assert len(sim_yaml._probes) == len(sim_dict._probes)
    assert set(sim_yaml._materials) == set(sim_dict._materials)


def test_example_yaml_loads():
    """The shipped example config must build and produce a sane grid."""
    from pathlib import Path

    example = (
        Path(__file__).resolve().parents[3]
        / "examples" / "config" / "microstrip_thru.yaml"
    )
    sim = simulation_from_yaml(example)
    shape = sim._build_grid().shape
    assert all(n > 0 for n in shape)
    assert len(sim._ports) == 2
    assert len(sim._probes) == 1



def test_execution_to_run_kwargs():
    rk = execution_to_run_kwargs(_CFG["execution"])
    assert rk["n_steps"] == 1200
    assert rk["compute_s_params"] is True
    assert rk["s_param_n_steps"] == 1200
    freqs = rk["s_param_freqs"]
    assert isinstance(freqs, np.ndarray)
    assert freqs.shape == (81,)
    assert freqs[0] == pytest.approx(2e9)
    assert freqs[-1] == pytest.approx(10e9)


def test_a_quoted_false_does_not_turn_a_load_into_a_source(tmp_path):
    from rfx.cli import main
    text = "\n".join([
        "frequency: {freq_max: 4.0e+9}", "domain: [0.024, 0.024, 0.024]", "dx: 0.0015", "boundary: pec", "sources:",
        "  - {type: port, position: [0.006, 0.012, 0.012]}",
        "  - {type: port, position: [0.018, 0.012, 0.012], excite: %s}",
        "probes: [{position: [0.018, 0.012, 0.012]}]", "execution: {n_steps: 8, compute_s_params: false}"])
    config = tmp_path / "case.yaml"
    config.write_text(text % '"false"')
    assert main(["run", str(config), "-o", str(tmp_path / "quoted.h5")]) == 1
    assert not (tmp_path / "quoted.h5").exists()
    config.write_text(text % "false")
    result = run_and_save(config, tmp_path / "plain.h5")
    assert not np.any(np.asarray(result.time_series)[:7])


@pytest.mark.parametrize("value", ["false", "no", "", None, 2, 0.0])
def test_a_port_needs_true_or_false_for_excite(value):
    cfg = copy.deepcopy(_CFG)
    cfg["sources"][1]["excite"] = value
    with pytest.raises(TypeError, match=r"sources\[1\] 'excite' must be true or false"):
        simulation_from_dict(cfg)
    with pytest.raises(TypeError, match="excite must be true or false"):
        Simulation(freq_max=4e9, domain=(0.024,) * 3, dx=1.5e-3, boundary="pec").add_port(
            (0.006, 0.012, 0.012), "ez", excite=value)


@pytest.mark.parametrize("key", ["n_steps", "s_param_n_steps", "s_param_n_freqs"])
def test_a_count_with_a_fraction_is_refused_not_cut(key):
    given = {**_CFG["execution"], key: 81.5}
    with pytest.raises(ValueError, match=f"{key}' must be a whole number, got 81.5"):
        execution_to_run_kwargs(given)
    np.testing.assert_equal(execution_to_run_kwargs({**given, key: "81"}), execution_to_run_kwargs({**given, key: 81}))


@pytest.mark.parametrize("path, name", [
    (("frequency", "freq_max"), "frequency 'freq_max'"), (("dx",), "config 'dx'"), (("domain", "x"), "domain"),
    (("sources", 1, "impedance"), r"sources\[1\] 'impedance'"), (("sources", 1, "position", 2), r"sources\[1\]"),
    (("sources", 0, "waveform", "f0"), "waveform 'gaussian_pulse' 'f0'"), (("materials", "fr4", "sigma"), "'sigma'")])
def test_true_is_no_number(path, name):
    cfg = copy.deepcopy(_CFG)
    *outer, last = path
    place = cfg
    for key in outer:
        place = place[key]
    place[last] = True
    with pytest.raises(ValueError, match=f"{name}.* must be a.*number.*got .*True"):
        simulation_from_dict(cfg)


def test_three_digits_of_text_are_no_corner_of_a_box():
    cfg = copy.deepcopy(_CFG)
    cfg["geometry"][0]["bounds"] = ["123", "456"]
    with pytest.raises(ValueError, match="box corners must each have 3 coordinates"):
        simulation_from_dict(cfg)


def test_the_absorber_and_the_s_parameter_switch_refuse_what_they_cannot_read():
    with pytest.raises(ValueError, match="'cpml_layers' must be a whole number, got 8.5"):
        simulation_from_dict({**copy.deepcopy(_CFG), "cpml_layers": 8.5})
    with pytest.raises(TypeError, match="'compute_s_params' must be true or false, got 'false'; write true or false, without quotes"):
        execution_to_run_kwargs({"n_steps": 8, "compute_s_params": "false"})
    assert execution_to_run_kwargs({"n_steps": 8, "compute_s_params": None}) == {"n_steps": 8}


def test_execution_partial_freq_sweep_errors():
    with pytest.raises(KeyError):
        execution_to_run_kwargs({"s_param_freq_start": 1e9})



def test_waveform_registry_and_builder():
    assert set(WAVEFORM_REGISTRY) == {"gaussian_pulse", "modulated_gaussian"}
    wf = waveform_from_config(
        {"type": "gaussian_pulse", "f0": 5e9, "bandwidth": 0.8}
    )
    assert isinstance(wf, GaussianPulse)
    assert wf.f0 == 5e9
    assert wf.bandwidth == 0.8


def test_waveform_unknown_type_raises():
    with pytest.raises(NotImplementedError):
        waveform_from_config({"type": "sawtooth", "f0": 1e9})


def test_waveform_gaussian_pulse_accepts_cutoff():
    """The #388 DC-floor warning's primary remedy (cutoff=4.5) must be
    reachable from the config/YAML lane for both pulse families."""
    wf = waveform_from_config(
        {"type": "gaussian_pulse", "f0": 2.2e9, "bandwidth": 1.2,
         "cutoff": 4.5}
    )
    assert isinstance(wf, GaussianPulse)
    assert wf.cutoff == 4.5
    wf_default = waveform_from_config(
        {"type": "gaussian_pulse", "f0": 2.2e9, "bandwidth": 1.2}
    )
    assert wf_default.cutoff == 3.0


def test_shape_box_and_unsupported():
    box = shape_from_config(
        {"shape": "box", "bounds": [[0, 0, 0], [1, 2, 3]]}
    )
    assert isinstance(box, Box)
    assert box.bounding_box() == ((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
    with pytest.raises(NotImplementedError):
        shape_from_config({"shape": "sphere", "radius": 1.0})


def test_unknown_top_level_key_raises():
    bad = dict(_CFG)
    bad["boundry"] = "cpml"
    with pytest.raises(KeyError):
        simulation_from_dict(bad)


@pytest.mark.parametrize("section,extra", [
    ("geometry", {"sigma": .5}),
    ("geometry", {"thickness": None}),
    ("thin_conductors", {"thicknes": 1e-7}),
    ("thin_conductors", {"thickness_m": 1e-7}),
    ("thin_conductors", {"material": "pec"}),
])
def test_unknown_box_key_names_the_entry_and_key(section, extra, tmp_path):
    import yaml

    if section == "geometry":
        entry = {"shape": "box", "bounds": [[.004, .004, .002], [.01, .008, .003]],
                 "material": "ptfe"}
        first = entry
    else:
        entry = {"shape": "box", "bounds": [[.004, .004, .002], [.01, .008, .002]],
                 "sigma_bulk": 1e5}
        first = {**entry, "thickness": 1e-7}
    cfg = {**_CFG, section: [first, {**entry, **extra}]}
    path = tmp_path / "box.yaml"
    path.write_text(yaml.safe_dump(cfg))
    for load, arg in ((simulation_from_dict, cfg), (simulation_from_yaml, path)):
        with pytest.raises(KeyError) as exc:
            load(arg)
        assert f"{section}[1]" in str(exc.value)
        assert repr(next(iter(extra))) in str(exc.value)


def test_box_key_check_does_not_hide_the_unsupported_shape():
    sphere = {"shape": "sphere", "radius": .001, "material": "pec"}
    with pytest.raises(NotImplementedError, match="sphere"):
        simulation_from_dict(dict(_CFG, geometry=[sphere]))


@pytest.mark.parametrize("params,resistance", [
    ({}, 2 / 7),
    ({"thickness": None}, 2 / 7),
    ({"thickness": 1e-7, "eps_r": 1.}, 100.),
])
def test_dc_film_thickness_sets_sheet_resistance(params, resistance):
    film = {"shape": "box", "bounds": [[.004, .004, .003], [.01, .008, .003]],
            "sigma_bulk": 1e5, **params}
    sim = simulation_from_dict(dict(_CFG, thin_conductors=[film]))
    assert sim._thin_conductors[0].sheet_resistance == pytest.approx(resistance)


@pytest.mark.parametrize("params,named", [
    ({"sigma_bulk": 1e5}, True),
    ({"sigma_bulk": 1e5, "thickness": None}, True),
    ({"sigma_bulk": 1e5, "thickness": 1e-7}, False),
    ({"sigma_bulk": 0., "thickness": None}, False),
    ({"sigma_bulk": 1e-320}, False),
    ({"sigma_bulk": 5.8e7}, False),
    ({"sigma_bulk": 5.8e7, "surface_impedance_f0": 8e9}, False),
])
def test_a_dc_film_without_a_thickness_names_the_default_and_its_resistance(params, named):
    import warnings

    film = {"shape": "box", "bounds": [[.004, .004, .003], [.01, .008, .003]], **params}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        simulation_from_dict(dict(_CFG, thin_conductors=[film]))
    said = [str(w.message) for w in seen if "no thickness given" in str(w.message)]
    assert len(said) == named
    if named:
        assert "thin_conductors[0]" in said[0] and "35 um" in said[0] and "0.2857 ohm per square" in said[0]


def test_frequency_unknown_key_raises():
    bad = dict(_CFG)
    bad["frequency"] = {"freq_max": 12e9, "freq_min": 1e9}
    with pytest.raises(KeyError):
        simulation_from_dict(bad)


def test_domain_unknown_key_raises():
    bad = dict(_CFG)
    bad["domain"] = {"x": 0.020, "y": 0.012, "z": 0.006, "w": 0.001}
    with pytest.raises(KeyError):
        simulation_from_dict(bad)


def test_domain_missing_axis_raises():
    bad = dict(_CFG)
    bad["domain"] = {"x": 0.020, "z": 0.006}
    with pytest.raises(KeyError):
        simulation_from_dict(bad)


def test_deferred_waveguide_port_raises():
    bad = {
        "frequency": {"freq_max": 1e10},
        "domain": {"x": 0.01, "y": 0.01, "z": 0.01},
        "dx": 0.001,
        "sources": [{"type": "waveguide", "position": [0, 0, 0]}],
    }
    with pytest.raises(NotImplementedError):
        simulation_from_dict(bad)


def test_missing_required_key_raises():
    with pytest.raises(KeyError):
        simulation_from_dict({"domain": {"x": 0.01, "y": 0.01, "z": 0.01}})


def test_soft_source_amplitude_kind_passthrough():
    cfg = {
        "frequency": {"freq_max": 1e10},
        "domain": {"x": 0.01, "y": 0.01, "z": 0.01},
        "boundary": "pec",
        "dx": 0.001,
        "sources": [
            {"type": "source", "position": [0.005, 0.005, 0.005],
             "component": "ez", "amplitude_kind": "current",
             "waveform": {"type": "gaussian_pulse", "f0": 5e9}},
        ],
    }
    sim = simulation_from_dict(cfg)
    assert sim._ports[0].amplitude_kind == "current"


def test_soft_source_without_amplitude_kind_means_current():
    cfg = {
        "frequency": {"freq_max": 1e10},
        "domain": {"x": 0.01, "y": 0.01, "z": 0.01},
        "boundary": "pec",
        "dx": 0.001,
        "sources": [
            {"type": "source", "position": [0.005, 0.005, 0.005],
             "component": "ez",
             "waveform": {"type": "gaussian_pulse", "f0": 5e9}},
        ],
    }
    with pytest.warns(DeprecationWarning, match="amplitude_kind"):
        sim = simulation_from_dict(cfg)
    assert sim._ports[0].amplitude_kind == "current"



@pytest.mark.slow
def test_full_run_matches_direct():
    run_kwargs = execution_to_run_kwargs(_CFG["execution"])
    sim_cfg = simulation_from_dict({**_CFG, "snap": "declared"})
    sim_dir = _build_direct(snap="declared")
    res_cfg = sim_cfg.run(**run_kwargs)
    res_dir = sim_dir.run(**run_kwargs)
    assert res_cfg.s_params.shape == res_dir.s_params.shape
    np.testing.assert_allclose(
        np.asarray(res_cfg.s_params), np.asarray(res_dir.s_params),
        rtol=1e-6, atol=1e-8,
    )



@pytest.mark.parametrize("length", [
    {"num_periods": 3.0},
    {"n_steps": 90},
    {"until_decay": 0.1, "decay_max_steps": 120},
], ids=["num_periods", "n_steps", "until_decay"])
def test_run_length_of_the_caller_replaces_every_length_in_the_file(length, tmp_path):
    """The saved record and S11 equal those of a file that sets no length."""
    import h5py
    import yaml

    from rfx.cli import main

    config = {
        "frequency": {"freq_max": 10e9},
        "domain": [0.012, 0.010, 0.008],
        "boundary": "pec",
        "dx": 0.002,
        "materials": {"fill": {"eps_r": 2.0, "sigma": 0.05}},
        "geometry": [{"shape": "box", "material": "fill",
                      "bounds": [[0, 0, 0], [0.012, 0.010, 0.008]]}],
        "sources": [{"type": "port", "position": [0.004, 0.004, 0.0], "component": "ez",
                     "impedance": 50.0, "extent": 0.008,
                     "waveform": {"type": "gaussian_pulse", "f0": 6e9, "bandwidth": 0.8}}],
        "probes": [{"position": [0.008, 0.006, 0.004], "component": "ez"}],
    }
    sweep = {"compute_s_params": True, "s_param_freq_start": 5e9,
             "s_param_freq_end": 8e9, "s_param_n_freqs": 4}

    def saved(name, lengths, override):
        path, output = tmp_path / f"{name}.yaml", tmp_path / f"{name}.h5"
        path.write_text(yaml.safe_dump({**config, "execution": {**sweep, **lengths}}))
        if set(override) == {"num_periods"}:
            assert main(["run", str(path), "--output", str(output),
                         "--num-periods", str(override["num_periods"])]) == 0
        else:
            run_and_save(path, output, **override)
        with h5py.File(output, "r") as result:
            return result["output/time_series"][:], result["output/s_params"][:]

    in_file = {"n_steps": 40, "s_param_n_steps": 40}
    record, s = saved("both", in_file, length)
    expected_record, expected_s = saved("caller", {}, length)
    file_record, file_s = saved("file", in_file, {})

    assert len(file_record) == 40
    assert len(record) == len(expected_record) > 40
    np.testing.assert_array_equal(record, expected_record)
    np.testing.assert_array_equal(s, expected_s)
    assert np.max(np.abs(s - file_s)) > 1e-3


def test_thin_conductor_entry_declares_a_sheet():
    """A zero-thickness Box under ``thin_conductors:`` becomes a sheet.

    Before #931 the front end had no way to say "sheet": a foil written as
    a geometry entry is a VOLUME, and one thinner than a cell is refused.
    """
    import warnings

    cfg = {
        "frequency": {"freq_max": 10e9},
        "domain": {"x": 0.02, "y": 0.02, "z": 0.02},
        "boundary": "pec",
        "dx": 0.001,
        "thin_conductors": [
            {"shape": "box",
             "bounds": [[0.004, 0.004, 0.010], [0.016, 0.016, 0.010]],
             "sigma_bulk": 5.8e7},
        ],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = simulation_from_dict(cfg)
        sheets: list = []
        _m, _d, _l, pec_mask, *_ = sim._assemble_materials(
            sim._build_grid(), pec_sheets=sheets)
    assert len(sim._thin_conductors) == 1
    assert len(sheets) == 1 and sheets[0].normal_axis == 2
    assert pec_mask is None, "a sheet owns no cell"


def test_thin_conductor_entry_needs_a_conductivity_or_an_f0():
    cfg = {
        "frequency": {"freq_max": 10e9},
        "domain": {"x": 0.02, "y": 0.02, "z": 0.02},
        "boundary": "pec",
        "dx": 0.001,
        "thin_conductors": [
            {"shape": "box",
             "bounds": [[0.004, 0.004, 0.010], [0.016, 0.016, 0.010]]},
        ],
    }
    with pytest.raises(ValueError, match="sigma_bulk"):
        simulation_from_dict(cfg)


def test_thin_conductors_must_be_a_list():
    cfg = {
        "frequency": {"freq_max": 10e9},
        "domain": {"x": 0.02, "y": 0.02, "z": 0.02},
        "boundary": "pec",
        "dx": 0.001,
        "thin_conductors": {"shape": "box"},
    }
    with pytest.raises(TypeError, match="thin_conductors"):
        simulation_from_dict(cfg)
