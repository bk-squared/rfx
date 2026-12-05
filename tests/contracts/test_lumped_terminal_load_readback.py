"""Load expectations use rational SI geometry and NumPy rounding only."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from rfx import Simulation


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_stored_port_load_is_observed(execution):
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .016), dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_port((.008, .008, .008), 'ez', impedance=50., excite=False)
    load = sim.port_terminal_readback(execution=execution).ports[0].load
    expected = np.float32(10.)
    assert np.nextafter(expected, np.float32(-np.inf)) <= load.own_sigma_s_per_m <= np.nextafter(expected, np.float32(np.inf))
    assert load.own_sigma_dtype == 'float32'
    assert load.aggregate_owner_ids == ['port[0]']
    assert load.application_state == 'applied'
    assert load.effective_operator['sigma_s_per_m'] == load.aggregate_sigma_s_per_m


def bulk_scene(impedance):
    from rfx import Box
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_material('bulk', eps_r=2., sigma=100.)
    sim.add(Box((0.,) * 3, (.016,) * 3), material='bulk')
    sim.add_port((.008,) * 3, 'ez', impedance=impedance, excite=False)
    return sim


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_nonfinite_stored_port_load_is_unavailable_and_json_safe(execution):
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0, precision='float32')
    sim.add_port((.008,) * 3, 'ez', impedance=1e-38, excite=False)
    report = sim.port_terminal_readback(execution=execution)
    load = report.ports[0].load
    assert load.own_sigma_dtype == 'float32'
    assert load.application_state == 'unavailable'
    assert 'nonfinite own load conductivity' in load.unavailable_reasons
    assert 'nonfinite aggregate load conductivity' in load.unavailable_reasons
    assert load.own_sigma_s_per_m is None
    assert load.own_conductance_s is None
    assert load.own_resistance_ohm is None
    assert load.aggregate_sigma_s_per_m is None
    assert load.aggregate_conductance_s is None
    assert load.effective_operator['sigma_s_per_m'] is None
    json.dumps(asdict(report), allow_nan=False)


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_bulk_larger_than_load_does_not_mask_its_final_addend(execution):
    load = bulk_scene(50.).port_terminal_readback(execution=execution).ports[0].load
    assert load.own_sigma_s_per_m == float(np.float32(10.))
    assert load.aggregate_sigma_s_per_m == float(np.float32(10.))
    assert load.aggregate_owner_ids == ['port[0]']
    assert load.effective_operator['sigma_s_per_m'] == float(np.float32(100.) + np.float32(10.))
    assert load.application_state == 'applied'


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_rounding_hidden_load_keeps_ownership_without_application_claim(execution):
    load = bulk_scene(1e12).port_terminal_readback(execution=execution).ports[0].load
    expected = np.float32(1 / (1e12 * .002))
    lo, hi = rounded_interval(expected, 'float32')
    assert lo <= load.own_sigma_s_per_m <= hi
    assert lo <= load.aggregate_sigma_s_per_m <= hi
    assert load.aggregate_owner_ids == ['port[0]']
    assert load.effective_operator['sigma_s_per_m'] == float(np.float32(100.))
    assert load.application_state == 'unavailable'
    assert 'own load increment rounded away during component load aggregation' in load.unavailable_reasons
    assert 'stored load aggregate is indistinguishable at the final component row dtype' in load.unavailable_reasons


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('impedances', [(50., 1e12), (1e12, 50.)])
def test_colocated_increment_can_round_away_in_the_component_load_store(execution, graded, impedances):
    profile = np.full(8, .002) if graded else None
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002, dy_profile=profile,
                     boundary='pec', cpml_layers=0)
    for impedance in impedances:
        sim.add_port((.008,) * 3, 'ez', impedance=impedance, excite=False)
    loads = [p.load for p in sim.port_terminal_readback(execution=execution).ports]
    strong = loads[impedances.index(50.)]
    weak = loads[impedances.index(1e12)]
    expected_large = np.float32(10.)
    expected_small = np.float32(1 / (1e12 * .002))
    lo, hi = rounded_interval(expected_small, 'float32')
    assert lo <= weak.own_sigma_s_per_m <= hi
    for load in loads:
        assert load.own_sigma_dtype == 'float32'
        assert load.aggregate_sigma_s_per_m == expected_large + expected_small
        assert load.aggregate_owner_ids == ['port[0]', 'port[1]']
    assert strong.application_state == 'applied'
    assert weak.application_state == 'unavailable'
    assert 'own load increment rounded away during component load aggregation' in weak.unavailable_reasons


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_actual_film_operand_follows_load_without_certifying_finite_contact(execution):
    from rfx import Box
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_thin_conductor(Box((0., 0., .008), (.016, .016, .008)),
                           sigma_bulk=100., thickness=.001)
    sim.add_port((.008,) * 3, 'ex', impedance=50., excite=False)
    port = sim.port_terminal_readback(execution=execution).ports[0]
    film = np.float32(100 * .001 / .002)
    assert port.load.effective_operator['sigma_s_per_m'] == float(np.float32(10.) + film)
    assert port.load.application_state == 'applied'
    assert port.edge_state == 'active'
    assert port.lower.contact_state == port.upper.contact_state == 'unavailable'
    assert any('finite-conductivity contact' in reason for reason in port.unavailable_reasons)


def graded_scene(component='ex', *, step=False, excite=False):
    widths = [np.full(8, .002), np.full(8, .003), np.full(8, .004)]
    if step:
        widths[1][2:4] = [.002, .004]
    sim = Simulation(freq_max=10e9, domain=tuple(float(a.sum()) for a in widths),
        dx=.002, dx_profile=widths[0], dy_profile=widths[1], dz_profile=widths[2],
        boundary='pec', cpml_layers=0)
    sim.add_port((.008, .008 if step else .012, .016), component,
                 impedance=50., excite=excite)
    return sim


def rounded_interval(value, dtype):
    correct = np.asarray(value, dtype=dtype)
    return (float(np.nextafter(correct, np.asarray(-np.inf, dtype=dtype))),
            float(np.nextafter(correct, np.asarray(np.inf, dtype=dtype))))


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('component,expected', [('ex', 10 / 3), ('ey', 7.5), ('ez', 40 / 3)])
def test_anisotropic_metrics_all_components(execution, component, expected):
    load = graded_scene(component).port_terminal_readback(execution=execution).ports[0].load
    lo, hi = rounded_interval(expected, 'float32')
    assert lo <= load.own_sigma_s_per_m <= hi
    assert load.own_sigma_dtype == 'float32'
    assert load.application_state == 'applied'
    assert load.own_stamp_stage == 'assemble_graded_ports'
    assert_independent_load_metrics(load, component)


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_spacing_step_reads_dual_not_either_adjacent_primal(execution):
    port = graded_scene(step=True).port_terminal_readback(execution=execution).ports[0]
    assert port.resolved_edge_index == [4, 3, 4]
    lo, hi = rounded_interval(10 / 3, 'float32')
    assert port.load.own_sigma_dtype == 'float32'
    assert lo <= port.load.own_sigma_s_per_m <= hi
    metric_lo, metric_hi = rounded_interval(.003, 'float32')
    assert metric_lo <= port.load.dual_transverse_m[0] <= metric_hi
    assert_independent_load_metrics(port.load, 'ex', step=True)


def test_colocated_passive_port_rlc_and_bulk_have_distinct_provenance(monkeypatch):
    import rfx.model.terminal_readback as readback
    original = readback._report

    def check_own_stamp_scope(request):
        assert set(request.stamps) == {'port[0]', 'port[1]'}
        return original(request)

    monkeypatch.setattr(readback, '_report', check_own_stamp_scope)
    sim = graded_scene()
    sim.add_port((.008, .012, .016), 'ex', impedance=100., excite=False)
    sim.add_lumped_rlc((.008, .012, .016), 'ex', R=200.)
    sim.add_material('loss', eps_r=2., sigma=.25)
    from rfx import Box
    sim.add(Box((.004, .006, .008), (.012, .018, .024)), material='loss')
    report = sim.port_terminal_readback()
    a, b = (p.load for p in report.ports)
    assert a.aggregate_owner_ids == ['lumped_rlc[0]', 'port[0]', 'port[1]']
    assert a.aggregate_sigma_s_per_m == b.aggregate_sigma_s_per_m
    assert a.own_sigma_s_per_m != b.own_sigma_s_per_m
    assert a.effective_operator['sigma_s_per_m'] > a.aggregate_sigma_s_per_m
    expected = np.float32(np.float32(5 / 6) + np.float32(10 / 3))
    expected = np.float32(expected + np.float32(5 / 3))
    lo, hi = rounded_interval(expected, 'float32')
    assert lo <= a.aggregate_sigma_s_per_m <= hi


def assert_independent_load_metrics(load, component, *, step=False):
    """Concrete producers round width stores to float32, then use host float scalars."""
    widths = np.asarray([2 / 1000, 3 / 1000, 4 / 1000], dtype=np.float32).astype(np.float64)
    duals = widths.copy()
    if step:
        adjacent = np.asarray([2 / 1000, 4 / 1000], dtype=np.float32).astype(np.float64)
        duals[1] = (adjacent[0] + adjacent[1]) / np.float64(2)
    axis = ('ex', 'ey', 'ez').index(component)
    primal = float(widths[axis])
    transverse = [float(duals[a]) for a in range(3) if a != axis]
    sigma = np.float32(primal / (50 * transverse[0] * transverse[1]))
    conductance = np.float64(sigma) * np.float64(transverse[0]) * np.float64(transverse[1]) / np.float64(primal)
    resistance = np.float64(1) / conductance
    assert load.primal_length_m == primal
    assert load.dual_transverse_m == transverse
    assert load.metric_dtypes == ['float64', 'float64', 'float64']
    g_lo, g_hi = rounded_interval(conductance, 'float64')
    r_lo, r_hi = rounded_interval(resistance, 'float64')
    assert g_lo <= load.own_conductance_s <= g_hi
    assert r_lo <= load.own_resistance_ohm <= r_hi


@pytest.mark.parametrize('component,axis', [('ex', 0), ('ey', 1), ('ez', 2)])
def test_edge_center_uses_geometric_nodes_not_rounded_stamp_length(component, axis):
    port = graded_scene(component).port_terminal_readback().ports[0]
    expected_lower = np.asarray([8 / 1000, 12 / 1000, 16 / 1000], dtype=np.float64)
    expected_upper = expected_lower.copy()
    expected_upper[axis] += np.asarray([2 / 1000, 3 / 1000, 4 / 1000], dtype=np.float64)[axis]
    expected_center = (expected_lower + expected_upper) / np.float64(2)
    for actual, expected in zip(port.resolved_edge_position_m, expected_center):
        lo, hi = rounded_interval(expected, 'float64')
        assert lo <= actual <= hi


@pytest.mark.parametrize('graded', [False, True])
def test_colocated_wire_owner_is_retained_without_a_wire_terminal_record(graded):
    if graded:
        sim = graded_scene('ex', excite=True)
        position, component = (.008, .012, .016), 'ex'
        widths = np.asarray([.002, .003, .004], dtype=np.float32).astype(np.float64)
    else:
        sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                         boundary='pec', cpml_layers=0)
        position, component = (.008,) * 3, 'ex'
        sim.add_port(position, component, impedance=50.)
        widths = np.asarray([.002] * 3, dtype=np.float64)
    sim.add_port(position, component, impedance=100., extent=.004, excite=False)
    report = sim.port_terminal_readback(execution='forward')
    assert len(report.ports) == 1
    load = report.ports[0].load
    own = np.float32(widths[0] / (50 * widths[1] * widths[2]))
    wire = np.float32(2 * widths[0] / (100 * widths[1] * widths[2]))
    expected_aggregate = np.float32(own + wire)
    lo, hi = rounded_interval(expected_aggregate, 'float32')
    assert lo <= load.aggregate_sigma_s_per_m <= hi
    assert load.aggregate_owner_ids == ['port[0]', 'port[1]']
    assert load.application_state == 'applied'


def test_colocated_msl_load_names_unavailable_aggregate_attribution():
    from dataclasses import replace
    from tests.unit.ports.test_msl_realized_port_contract import _model
    sim, _ = _model()
    sim._msl_ports[0] = replace(sim._msl_ports[0], excite=False, waveform=None)
    sim.add_port((.008, .012, .008), 'ez', impedance=50.)
    report = sim.port_terminal_readback(execution='forward')
    assert len(report.ports) == 1
    load = report.ports[0].load
    assert load.own_sigma_s_per_m == 20.
    assert load.aggregate_sigma_s_per_m > 20.
    assert load.application_state == 'unavailable'
    assert 'aggregate load attribution for MSL port stamps unavailable' in load.unavailable_reasons
