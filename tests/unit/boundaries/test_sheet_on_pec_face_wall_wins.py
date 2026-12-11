"""Tangential E at a PEC wall is zero even where a resistive sheet ends."""
import warnings

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation


def wall_scene(graded=False):
    mesh = {'dz_profile': np.array([.9, 1.1, 1., 1., 1., .9, 1.1, 1., 1.]) * 1e-3} if graded else {}
    sim = Simulation(30e9, (.013, .011, .009), dx=.001,
                     boundary='pec', cpml_layers=0, **mesh)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim.add_thin_conductor(Box((0., (2 - .35) * .001, .004), (.013, (8 + .35) * .001, .004)),
                               sigma_bulk=1e4, surface_impedance_f0=12e9)
    sim.add_source((.003, .005, .003), 'ey',
                   waveform=GaussianPulse(f0=12e9), amplitude_kind='field')
    sim.add_probe((.002, .005, .004), 'ey')
    sim.add_probe((.011, .006, .004), 'ey')
    return sim


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
def test_sheet_on_pec_face_wall_wins(graded):
    sim = wall_scene(graded)
    result = sim.run(n_steps=160, skip_preflight=True)
    ey = np.asarray(result.state.ey)
    assert np.max(np.abs(np.asarray(result.time_series)), axis=0).min() > 0
    assert np.any(ey[1, 2:8, 4] != 0) and np.any(ey[-2, 2:8, 4] != 0)
    assert np.all(ey[[0, -1], :, :] == 0.0), 'PEC wall tangential E must be exactly zero where the sheet touches it'


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
def test_runner_excludes_final_pec_edges_from_sheet_operator(graded, monkeypatch):
    import rfx.model.conductors as conductors
    import rfx.runners.nonuniform as nonuniform
    import rfx.simulation as simulation
    from rfx.model.conductors import RealizedConductors

    original = RealizedConductors.sheet_context
    original_clear = conductors.clear_conductor_edges
    owner = nonuniform if graded else simulation
    run_name = 'run_nonuniform' if graded else 'run'
    original_run = getattr(owner, run_name)
    seen = []
    cleared = []
    stepper = []

    def clear(state, cells, **kwargs):
        before = tuple(np.asarray(a).copy() for a in state.pec_edges)
        result = original_clear(state, cells, **kwargs)
        if kwargs['port_kind'] == 'lumped':
            cleared.append((before, tuple(np.asarray(a).copy() for a in result.pec_edges)))
        return result

    def run(*args, **kwargs):
        stepper.append(tuple(np.asarray(a).copy() for a in kwargs['pec_edge_masks']))
        return original_run(*args, **kwargs)

    def capture(self, edges):
        result = original(self, edges)
        if edges is not None and result is not None:
            seen.append((edges, original(self, None), result))
        return result

    monkeypatch.setattr(RealizedConductors, 'sheet_context', capture)
    monkeypatch.setattr(conductors, 'clear_conductor_edges', clear)
    monkeypatch.setattr(owner, run_name, run)
    sim = wall_scene(graded)
    sim.add(Box((.004, .004, .003), (.007, .007, .005)), material='pec')
    sim.add_port((.005, .005, .004), 'ey', excite=False)
    sim.run(n_steps=2, skip_preflight=True, compute_s_params=False)
    assert seen and cleared and len(stepper) == 1
    before, after = cleared[-1]
    assert any(np.any(a != b) for a, b in zip(before, after))
    for edges, _, _ in seen:
        for actual, expected, released in zip(edges, stepper[0], after):
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual, released)
    overlaps = 0
    for edges, bare, actual in seen:
        for axis, name in enumerate(('mask_ex', 'mask_ey', 'mask_ez')):
            bare_mask = getattr(bare, name)
            if bare_mask is None:
                continue
            overlap = np.asarray(bare_mask) & np.asarray(edges[axis])
            overlaps += np.count_nonzero(overlap)
            actual_mask = getattr(actual, name)
            if actual_mask is not None:
                assert not np.any(np.asarray(actual_mask) & overlap)
    assert overlaps > 0
