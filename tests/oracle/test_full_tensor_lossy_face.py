"""Check loss convergence and frequency accuracy for a slab in a PEC cavity.

The signed frequency errors in ppm come from the validation script on the
staircase-conductivity implementation (CPU, float64, 2 ns, σ = 0.242 S/m).
Each row lists the three TM then two TE roots in increasing family frequency.
Compare at one ppm resolution, rounding the absolute baseline outwards.
"""

import math

import pytest

from scripts.validation.full_tensor_lossy_face import validate

BASELINE_PPM = {
    13: (17.525999, -473.502847, -1118.519695, -162.989319, -1459.692030),
    17: (8.539198, -277.717852, -657.134413, -95.277149, -856.976660),
}


@pytest.mark.slow
def test_full_tensor_lossy_face():
    """Guard against regressions in TM and TE loss and frequency at N = 13 and 17.

    The order check here uses two meshes. The convergence verdict belongs
    to the three-mesh cluster record including N = 25. Frequency errors are
    checked at 1 ppm resolution with each absolute baseline rounded up.
    """
    meshes = {}
    for n, baseline in BASELINE_PPM.items():
        result = validate(n)
        meshes[n] = result["modes"]
        assert result["face_fill"] == pytest.approx(0.75)
        for mode, ppm in zip(meshes[n], baseline, strict=True):
            assert mode["q_spread"] <= 0.01, mode
            assert mode["max_error"] <= 1e-3, mode
            assert abs(mode["frequency_error"]) * 1e6 <= math.ceil(abs(ppm)), mode
    for first, second in zip(meshes[13], meshes[17], strict=True):
        assert abs(second["e"]) <= 0.01, second
        assert abs(second["e"]) <= abs(first["e"]) * (13 / 17) ** 1.5, (first, second)
