"""Equal precision and stencil requests must give the same probe records."""

import jax
import numpy as np
import pytest

from rfx import Simulation
from tests.contracts.run_forward_census import (
    SOURCE,
    base_scene,
    compare_l2,
    freeze,
    invoke,
    l2_differences,
    observables,
)


def _check_probe(result):
    trace = np.asarray(result.time_series)
    assert trace.shape == (150, 1)
    assert np.isfinite(trace).all() and np.any(trace)


@pytest.mark.parametrize(
    "path,precision",
    [("uniform", "float64"), ("graded", "float64"), ("uniform", "mixed")],
)
def test_run_forward_precision_observables(path, precision):
    def box():
        sim = base_scene(path, source=False, boundary="cpml", precision=precision)
        return sim.add_source(SOURCE, "ez", amplitude_kind="field")

    with jax.enable_x64():
        run = invoke(box(), "run", path, 150)
        forward = invoke(box(), "forward", path, 150)
        _check_probe(run)
        assert run.state.ez.dtype == (np.float16 if precision == "mixed" else np.float64)
        assert run.dt == forward.dt
        left, right = observables(run), observables(forward)
        comparison = compare_l2(
            left["arrays"], right["arrays"],
            left_raises=left["raises"], right_raises=right["raises"],
        )
        assert "time_series" in comparison["observables"]
        assert not l2_differences(comparison)


def test_run_forward_fourth_order_probe():
    def cavity():
        sim = Simulation(
            freq_max=40e9, domain=(8e-3,) * 3, dx=0.5e-3, boundary="pec", stencil_order=4,
        )
        sim.add_source((3e-3, 4e-3, 4e-3), "ez", amplitude_kind="field")
        return sim.add_probe((5e-3, 4e-3, 4e-3), "ez")

    run = invoke(cavity(), "run", "uniform", 150)
    forward = invoke(cavity(), "forward", "uniform", 150)
    _check_probe(run)
    assert run.dt == forward.dt
    assert freeze(run.time_series) == freeze(forward.time_series)
