"""Literal boundary cases for coaxial extraction status."""

import jax
import numpy as np
import pytest

from rfx.sparams._coax_status import coax_extraction_status
from rfx.measurement.coax_records import coaxial_line_reflection_from_plane_voltages


@pytest.mark.parametrize(
    "annulus_cells,residual,traced,expected",
    [
        pytest.param(3.4, [1.0], False, "under_resolved", id="under-resolved-concrete"),
        pytest.param(3.4, None, True, "under_resolved", id="under-resolved-traced"),
        pytest.param(3.5, None, True, "differentiable", id="resolved-traced"),
        pytest.param(3.5, [0.0, 0.1], False, "passed", id="residual-at-threshold"),
        pytest.param(3.5, [0.0, 0.1000001], False, "contaminated", id="residual-above-threshold"),
        pytest.param(3.5, [0.0, float("nan")], False, "contaminated", id="no-wave-found"),
        pytest.param(3.5, [1.0], True, "differentiable", id="traced-ignores-residual"),
    ],
)
def test_coax_extraction_status(annulus_cells, residual, traced, expected):
    recurrence_residual = None if residual is None else np.asarray(residual)
    assert coax_extraction_status(
        annulus_cells, recurrence_residual, traced=traced,
    ) == expected


@pytest.mark.parametrize("step,readable", [(1, False), (-1, False), (1j, True)])
def test_exact_recurrence_needs_distinguishable_waves(step, readable):
    n = np.arange(12)
    voltage = (step ** n).astype(np.complex64)

    def fit(v):
        return coaxial_line_reflection_from_plane_voltages(.001 * n, v, reference_plane_m=0.)

    for read in (fit, jax.jit(fit)):
        out = read(voltage)
        assert bool(out.propagating_ok) == readable
        assert np.isfinite(out.reflection) == readable
        if readable:
            assert abs(out.reflection) < 1e-5
            assert out.recurrence_residual == 0
        else:
            assert np.isnan(out.recurrence_residual)
        status = coax_extraction_status(4, [out.recurrence_residual], traced=False, s_params=out.reflection)
        assert status == ("passed" if readable else "contaminated")


@pytest.mark.parametrize("shape", [(3,), (2, 2, 3)])
def test_clean_ladders_cannot_certify_an_unreadable_s_entry(shape):
    s = np.zeros(shape, complex)
    s.flat[-1] = np.nan
    assert coax_extraction_status(4, np.zeros(shape), traced=False, s_params=s) == "contaminated"


@pytest.mark.parametrize("offset", [-0.01, -1e-3, 0.0, 1e-3, 0.01])
def test_a_clean_line_passes_near_a_quarter_wave_between_planes(offset):
    wave = 0.5 * np.pi * (1 + offset) * np.arange(12)
    voltage = np.exp(1j * wave) + 0.5 * np.exp(-1j * wave)
    rng = np.random.default_rng(0)
    error = rng.normal(size=12) + 1j * rng.normal(size=12)
    error *= 1e-3 / np.sqrt(np.mean(np.abs(error) ** 2))

    out = coaxial_line_reflection_from_plane_voltages(
        0.001 * np.arange(12), voltage + error, reference_plane_m=0.0)

    assert abs(out.reflection - 0.5) < 0.01
    assert coax_extraction_status(4, [out.recurrence_residual], traced=False) == "passed"


def test_a_wrong_recurrence_is_still_contaminated_at_a_quarter_wave():
    voltage = np.random.default_rng(1).normal(size=12) + 0j

    out = coaxial_line_reflection_from_plane_voltages(
        0.001 * np.arange(12), voltage, reference_plane_m=0.0)

    assert coax_extraction_status(4, [out.recurrence_residual], traced=False) == "contaminated"


@pytest.mark.parametrize("verdicts,expected", [
    (("pass",), "passed"),
    (("fail",), "contaminated"),
    (("undetermined",), "undetermined"),
    (("pass", "fail"), "contaminated"),
    (("undetermined", "fail"), "contaminated"),
    (("pass", "undetermined"), "undetermined"),
])
def test_only_a_settled_record_of_every_drive_passes(verdicts, expected):
    settling = [{"status": verdict} for verdict in verdicts]
    assert coax_extraction_status(4, [0.0], traced=False, settling=settling) == expected
