"""Check loss convergence and frequency accuracy for a slab in a PEC cavity.

The signed frequency errors in ppm come from the validation script on the
staircase-conductivity implementation (CPU, float64, 2 ns, σ = 0.242 S/m).
Each row lists the three TM then two TE roots in increasing family frequency.
Compare at one ppm resolution, rounding the absolute baseline outwards.
"""

import math

import pytest

from scripts.validation.lossy_dielectric_face import validate

BASELINE_PPM = {
    13: (17.525999, -473.502847, -1118.519695, -162.989319, -1459.692030),
    17: (8.539198, -277.717852, -657.134413, -95.277149, -856.976660),
}
ORDER = (13 / 17) ** 1.5
MODES = pytest.mark.parametrize("smoothing", [True, "full_tensor"], ids=["true", "full_tensor"])


def judge(meshes):
    """Every identified pole is clean, and the loss error is small and falls at least as N^-1.5."""
    for result in meshes:
        assert result["face_fill"] == pytest.approx(0.75)
        for mode in result["modes"]:
            assert mode["q_spread"] <= 0.01, mode
            assert mode["max_error"] <= 1e-3, mode
    for first, second in zip(*(result["modes"] for result in meshes), strict=True):
        assert abs(second["e"]) <= 0.01, second
        assert abs(second["e"]) <= abs(first["e"]) * ORDER, (first, second)


@pytest.mark.slow
@MODES
def test_lossy_dielectric_face(smoothing):
    """Guard against regressions in TM and TE loss and frequency at N = 13 and 17.

    The order check here uses two meshes. The convergence verdict belongs
    to the three-mesh cluster record including N = 25. Frequency errors are
    checked at 1 ppm resolution with each absolute baseline rounded up.
    """
    meshes = [validate(n, smoothing) for n in BASELINE_PPM]
    judge(meshes)
    for result, baseline in zip(meshes, BASELINE_PPM.values(), strict=True):
        for mode, ppm in zip(result["modes"], baseline, strict=True):
            assert abs(mode["frequency_error"]) * 1e6 <= math.ceil(abs(ppm)), mode


@pytest.mark.slow
@MODES
def test_lossy_dielectric_face_on_a_graded_mesh(smoothing):
    judge([validate(n, smoothing, graded=True) for n in (13, 17)])
