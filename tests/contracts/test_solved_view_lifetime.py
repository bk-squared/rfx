"""A solved view lives only with the simulation that produced it."""

import copy
import gc
import pickle
import weakref

from rfx import Simulation


class Pulse:
    def __call__(self, time):
        return 1.0 + 0.0 * time


def _model():
    sim = Simulation(10e9, (.006,) * 3, dx=.001, boundary="pec")
    pulse = Pulse()
    pulse.owner = sim
    sim.add_source((.003,) * 3, "ez", waveform=pulse, amplitude_kind="current")
    return sim


def test_source_back_reference_allows_collection_after_solve():
    def solve():
        sim = _model()
        result = sim.run(n_steps=4, compute_s_params=False, skip_preflight=True)
        sim.clear_inspection_cache()
        assert sim.realized_geometry().realization_table is result.realized_geometry.realization_table
        return weakref.ref(sim)

    owner = solve()
    gc.collect()
    assert owner() is None


def test_copies_build_their_own_geometry_after_solve():
    sim = _model()
    result = sim.run(n_steps=4, compute_s_params=False, skip_preflight=True)
    solved = result.realized_geometry.realization_table
    for other in (copy.copy(sim), copy.deepcopy(sim), pickle.loads(pickle.dumps(sim))):
        first = other.realized_geometry()
        assert first.realization_table is not solved
        assert other.realized_geometry() is first
    assert sim.realized_geometry().realization_table is solved
