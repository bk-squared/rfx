"""Declared drive and export contracts."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.contracts.test_coax_port_model_and_drive import capture, scene
from tests.contracts.run_forward_census import build_p_floquet


@pytest.mark.parametrize('kind', ['coax', 'floquet'])
def test_realized_source_cell_is_source_dominated(monkeypatch, kind):
    sim = scene() if kind == 'coax' else build_p_floquet('uniform')
    if kind == 'floquet':
        sim._ports.clear()
        sim._probes.clear()
    seen = capture(monkeypatch, sim, 'run')
    source = seen['sources'][0]
    grid = seen['grid']
    position = tuple(grid.node_of(axis, int(index)) for axis, index in enumerate((source.i, source.j, source.k)))
    sim.add_probe(position, component=source.component)
    result = SimpleNamespace(grid=grid, time_series=np.zeros((1, 1)))
    assert sim._settling_probe_selection(result)[0][2] == 1


def test_declared_coax_pin_is_not_source_dominated(monkeypatch):
    sim = scene()
    seen = capture(monkeypatch, sim, 'run')
    sim.add_probe(sim._coaxial_ports[0].position, component='ez')
    result = SimpleNamespace(grid=seen['grid'], time_series=np.zeros((1, 1)))
    assert sim._settling_probe_selection(result)[0][2] == 0


@pytest.mark.parametrize(('builder', 'attribute'), [
    ('add_source', '_ports'),
    ('add_polarized_source', '_ports'),
    ('add_port', '_ports'),
    ('add_msl_port', '_msl_ports'),
    ('add_coaxial_port', '_coaxial_ports'),
    ('add_waveguide_port', '_waveguide_ports'),
    ('add_floquet_port', '_floquet_ports'),
    ('add_tfsf_source', '_tfsf'),
])
def test_declared_builder_drives(builder, attribute):
    from rfx._declarations import drives
    from tests.contracts.test_declaration_registry import declare, model
    sim = model()
    declare(sim, builder)
    entries = getattr(sim, attribute)
    expected = (entries,) if attribute == '_tfsf' else tuple(entries)
    actual = tuple(drives(sim))
    assert len(actual) == len(expected)
    assert all(a is b for a, b in zip(actual, expected))
    assert not sim.preflight().by_code('no_sources')


@pytest.mark.parametrize('kind', ['rlc', 'passive', 'passive_msl'])
def test_passive_only_has_no_sources(kind):
    from rfx._declarations import drives
    from tests.contracts.test_declaration_registry import declare, model, POINT
    sim = model()
    if kind == 'rlc':
        declare(sim, 'add_lumped_rlc')
    elif kind == 'passive':
        sim.add_port(POINT, excite=False)
    else:
        sim.add_msl_port(POINT, width=.002, height=.002, excite=False)
    assert not tuple(drives(sim))
    assert sim.preflight().by_code('no_sources')


@pytest.mark.parametrize(('export', 'message'), [
    ('design', 'add_wall_loss is not carried by the design document'),
    ('scene artifact export', 'add_wall_loss: scene artifact export: the wall operator is not joined to this lane; use uniform or graded run()/forward() with staircase PEC walls'),
    ('export_geometry_json', 'add_wall_loss: export_geometry_json: the wall operator is not joined to this lane; use uniform or graded run()/forward() with staircase PEC walls'),
    ('save_experiment_report', 'add_wall_loss: save_experiment_report: the wall operator is not joined to this lane; use uniform or graded run()/forward() with staircase PEC walls'),
    ('save_simulation_dataset', 'add_wall_loss: save_simulation_dataset: the wall operator is not joined to this lane; use uniform or graded run()/forward() with staircase PEC walls'),
])
def test_export_wall_loss_refusal(export, message, tmp_path):
    from rfx.artifacts import build_scene_artifact
    from rfx.errors import RfxRefusal
    from rfx.interop._design import design_to_dict
    from rfx.interop._errors import UnsupportedDesignFeature
    from rfx.io import export_geometry_json, save_experiment_report, save_simulation_dataset
    from tests.contracts.test_declaration_registry import declare, model
    sim = model()
    declare(sim, 'add_wall_loss')
    calls = {
        'design': lambda: design_to_dict(sim),
        'scene artifact export': lambda: build_scene_artifact(sim),
        'export_geometry_json': lambda: export_geometry_json(tmp_path / 'geometry.json', sim),
        'save_experiment_report': lambda: save_experiment_report(tmp_path / 'report.json', sim, None),
        'save_simulation_dataset': lambda: save_simulation_dataset(tmp_path / 'dataset.npz', sim, None),
    }
    with pytest.raises(UnsupportedDesignFeature if export == 'design' else RfxRefusal) as error:
        calls[export]()
    assert type(error.value) is (UnsupportedDesignFeature if export == 'design' else RfxRefusal)
    assert str(error.value) == message


def test_export_energy_windows_refusal():
    from rfx.interop._design import design_to_dict
    from rfx.interop._errors import UnsupportedDesignFeature
    from tests.contracts.test_declaration_registry import declare, model
    sim = model()
    declare(sim, 'add_energy_windows')
    with pytest.raises(UnsupportedDesignFeature) as error:
        design_to_dict(sim)
    assert type(error.value) is UnsupportedDesignFeature
    assert str(error.value) == 'add_energy_windows is not carried by the design document'


def test_design_time_recorded_plane_refusal():
    from rfx.interop._design import design_to_dict
    from rfx.interop._errors import UnsupportedDesignFeature
    from tests.contracts.test_declaration_registry import model
    sim = model()
    sim._time_recorded_dft_planes = (0,)
    with pytest.raises(UnsupportedDesignFeature) as error:
        design_to_dict(sim)
    assert str(error.value) == 'a time-recorded DFT plane selection is driver state the design document does not carry'


def test_passive_port_cell_stays_source_dominated():
    """A probe on an ``excite=False`` port's cell keeps the flag it had before the drive registry."""
    from rfx import Simulation
    sim = Simulation(freq_max=10e9, domain=(.01, .01, .01), dx=.001, boundary="pec")
    sim.add_port((.005, .005, .005), component="ez", impedance=50.0, excite=False)
    sim.add_source((.003, .003, .003), component="ez")
    sim.add_probe((.005, .005, .005), component="ez")
    sim.add_probe((.007, .007, .007), component="ez")
    result = sim.run(n_steps=3, skip_preflight=True)
    assert [row[2] for row in sim._settling_probe_selection(result)] == [1, 0]
