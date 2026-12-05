"""Load expectations use rational SI geometry and NumPy rounding only."""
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
    lo, hi = rounded_interval(expected, load.own_sigma_dtype)
    assert lo <= load.own_sigma_s_per_m <= hi
    assert load.application_state == 'applied'
    assert load.own_stamp_stage == 'assemble_graded_ports'
    assert load.own_conductance_s == load.own_sigma_s_per_m * np.prod(load.dual_transverse_m) / load.primal_length_m


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_spacing_step_reads_dual_not_either_adjacent_primal(execution):
    port = graded_scene(step=True).port_terminal_readback(execution=execution).ports[0]
    assert port.resolved_edge_index == [4, 3, 4]
    lo, hi = rounded_interval(10 / 3, port.load.own_sigma_dtype)
    assert lo <= port.load.own_sigma_s_per_m <= hi
    metric_lo, metric_hi = rounded_interval(.003, 'float32')
    assert metric_lo <= port.load.dual_transverse_m[0] <= metric_hi


def test_colocated_passive_port_rlc_and_bulk_have_distinct_provenance():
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
