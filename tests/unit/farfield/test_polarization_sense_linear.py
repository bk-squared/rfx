"""A linearly polarized far field has no handedness, whatever its common phase, and an ellipse keeps its shape."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import FarFieldResult, axial_ratio_dB, polarization_sense, polarization_tilt

THETA = np.linspace(0.0, np.pi, 241)
PHI = np.array([0.0, np.pi / 2])


def far_field(ratio, dtype):
    common = np.exp(1j * (0.121 + 0.79 * THETA + np.array([0.0, 1.3, 2.9])[:, None]))[:, :, None] * np.ones((1, 1, 2))
    e_theta = common.astype(dtype)
    return FarFieldResult(e_theta, (ratio * e_theta).astype(dtype), THETA, PHI, np.array([1.0, 2.0, 3.0]) * 1e9)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("ratio", [1.0, 0.25, -4.0, 0.3, -1.7, 1e-3])
def test_linear_waves_have_no_hand(ratio, dtype):
    assert not polarization_sense(far_field(ratio, dtype)).any()


def test_the_rounding_of_recorded_fields_is_not_a_hand():
    """A dipole along x recorded in complex64 reads |S3| / S0 up to 8e-8 with either sign, in a complex128 far field."""
    for sign in (1, -1):
        assert not polarization_sense(far_field(1.0 - sign * 1e-7j, np.complex128)).any()


@pytest.mark.parametrize("dtype, quadrature", [(np.complex64, 1e-5), (np.complex128, 1e-5), (np.complex128, 1.0)])
def test_an_ellipse_keeps_its_hand(dtype, quadrature):
    for sign in (1, -1):
        sense = polarization_sense(far_field(1.0 - sign * 1j * quadrature, dtype))
        assert (sense == sign).all()


@pytest.mark.parametrize("xp", [np, jnp])
@pytest.mark.parametrize("ratio, axial_db, hand", [
    (-1j, 0.0, 1), (1j, 0.0, -1), (0.6 - 0.8j, 20 * np.log10(2), 1), (0.6 + 0.8j, 20 * np.log10(2), -1),
])
def test_the_ellipse_does_not_depend_on_the_strength_of_the_field(xp, ratio, axial_db, hand):
    strength = np.logspace(-6, -36, 31)
    e_theta = (strength[:, None, None] * np.exp(1j * np.linspace(0, 6, 9))[:, None]).astype(np.complex64)
    ff = FarFieldResult(xp.asarray(e_theta), xp.asarray((ratio * e_theta).astype(np.complex64)),
                        np.linspace(0, np.pi, 9), np.zeros(1), strength)
    np.testing.assert_allclose(axial_ratio_dB(ff), axial_db, atol=2e-5)
    assert (polarization_sense(ff) == hand).all()
    if axial_db:
        np.testing.assert_allclose(polarization_tilt(ff), np.pi / 4, atol=2e-6)
