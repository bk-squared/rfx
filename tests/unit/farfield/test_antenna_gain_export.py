"""CSV gain uses the full-sphere IEEE/realized normalization (#1369)."""
import numpy as np
import pytest

from rfx.antenna import (
    ETA_0, antenna_efficiency, antenna_gain, antenna_gain_dB,
    _total_radiated_power,
)
from rfx.errors import AccuracyWarning
from rfx.farfield import FarFieldResult, directivity
from rfx.io import export_radiation_pattern


def _dipole(theta, phi):
    electric = np.sin(theta)[None, :, None] * np.ones((1, 1, len(phi)), complex)
    return FarFieldResult(electric, np.zeros_like(electric), theta, phi, np.array([3e9]))


@pytest.mark.parametrize("power_kind", ["ieee", "scalar", "per_frequency"])
def test_short_dipole_export_gain(tmp_path, power_kind):
    """For sin^3(theta), endpoint first derivatives vanish, so the trapezoid power integral
    has relative error h^4/80 + O(h^6), ~1.2e-9 here; CSV rounding dominates, so allow
    1e-6 dB."""
    theta = np.linspace(0, np.pi, 181)
    phi = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    amplitude = np.array([1.0, 3.0])[:, None, None]
    electric = amplitude * np.sin(theta)[None, :, None] * np.ones((1, 1, len(phi)), complex)
    ff = FarFieldResult(electric, np.zeros_like(electric), theta, phi, np.array([3e9, 5e9]))
    power = _total_radiated_power(ff)
    input_power = {"ieee": None, "scalar": 2 * power[1], "per_frequency": 2 * power}[power_kind]
    path = tmp_path / "dipole.csv"
    export_radiation_pattern(path, ff, freq_idx=1, input_power=input_power)
    csv = np.genfromtxt(path, delimiter=",", names=True)
    expected = antenna_gain_dB(ff, input_power=input_power)[1].ravel()
    CSV_RELATIVE_ROUNDING = 5e-7
    np.testing.assert_allclose(csv["gain_dBi"], expected, rtol=CSV_RELATIVE_ROUNDING, atol=CSV_RELATIVE_ROUNDING)
    peak = np.max(csv["gain_dBi"])
    analytic = 10 * np.log10(1.5 if input_power is None else 0.75)
    assert abs(peak - analytic) < 1e-6
    print(f"\n{power_kind}: exported_peak_dBi={peak:.9f}, analytic_dBi={analytic:.9f}")


@pytest.mark.parametrize("missing", [np.nan, 0.0, -1.0, np.inf])
def test_no_gain_without_a_positive_reference(tmp_path, missing):
    theta, phi = np.linspace(0, np.pi, 181), np.linspace(0, 2 * np.pi, 24, endpoint=False)
    electric = 1e-14 * np.sin(theta)[None, :, None] * np.ones((2, 1, len(phi)), complex)
    ff = FarFieldResult(electric, np.zeros_like(electric), theta, phi, np.array([3e9, 5e9]))
    power = _total_radiated_power(ff) * np.array([2.0, missing])
    path = tmp_path / "dipole.csv"
    with pytest.warns(AccuracyWarning, match="input_power is missing, zero or negative at 5 GHz"):
        gain = antenna_gain_dB(ff, input_power=power)
    with pytest.warns(AccuracyWarning, match="antenna_efficiency.* at 5 GHz"):
        efficiency = antenna_efficiency(ff, power)
    with pytest.warns(AccuracyWarning, match="at 5 GHz"):
        export_radiation_pattern(path, ff, freq_idx=1, input_power=power)
    assert abs(gain[0].max() - 10 * np.log10(0.75)) < 1e-6 and abs(efficiency[0] - 0.5) < 1e-6
    assert np.isnan(gain[1]).all() and np.isnan(efficiency[1])
    assert np.isnan(np.genfromtxt(path, delimiter=",", names=True)["gain_dBi"]).all()


_PARTIAL_GRIDS = [
    pytest.param(np.linspace(0, np.pi, 181), np.array([0.0, np.pi / 2]), id="E-H-cuts"),
    pytest.param(np.linspace(0, np.pi / 2, 91),
                 np.linspace(0, 2 * np.pi, 24, endpoint=False), id="upper-hemisphere"),
    pytest.param(np.linspace(0, np.pi, 181), np.linspace(0, np.pi, 181), id="half-phi"),
]


@pytest.mark.parametrize("theta,phi", _PARTIAL_GRIDS)
@pytest.mark.parametrize("metric", ["power", "gain", "gain_dB", "efficiency", "directivity", "export"])
def test_partial_sphere_refused(tmp_path, theta, phi, metric):
    """Supplying input power cannot supply the missing P_rad numerator of antenna efficiency."""
    ff = _dipole(theta, phi)
    calls = {
        "power": lambda: _total_radiated_power(ff),
        "gain": lambda: antenna_gain(ff),
        "gain_dB": lambda: antenna_gain_dB(ff),
        "efficiency": lambda: antenna_efficiency(ff, input_power=1.0),
        "directivity": lambda: directivity(ff),
        "export": lambda: export_radiation_pattern(tmp_path / "partial.csv", ff),
    }
    with pytest.raises(ValueError, match="full-sphere coverage") as exc:
        calls[metric]()
    message = str(exc.value)
    assert "theta must span [0, pi]" in message and "half-step" in message
    assert "phi must span a full turn" in message and "exactly one sample" in message
    assert "Realized gain with input_power needs no full-sphere coverage" in message
    assert not (tmp_path / "partial.csv").exists()


@pytest.mark.parametrize("phi", [np.array([0.0]), np.linspace(0, 2 * np.pi, 24, endpoint=False)],
                         ids=["axisymmetric-single-cut", "full-sphere"])
def test_short_dipole_absolute_gain(tmp_path, phi):
    ff = _dipole(np.linspace(0, np.pi, 181), phi)
    analytic = 10 * np.log10(1.5)
    assert abs(antenna_gain_dB(ff).max() - analytic) < 1e-8
    assert abs(directivity(ff)[0] - analytic) < 1e-8
    path = tmp_path / "dipole.csv"
    export_radiation_pattern(path, ff)
    csv = np.genfromtxt(path, delimiter=",", names=True)
    assert abs(csv["gain_dBi"].max() - analytic) < 1e-6


@pytest.mark.parametrize("theta,phi", _PARTIAL_GRIDS)
@pytest.mark.parametrize("per_frequency", [False, True])
def test_partial_sphere_realized_gain(tmp_path, monkeypatch, theta, phi, per_frequency):
    """Twice the analytic full-sphere dipole power of 4*pi/(3*eta_0) gives 0.75 peak
    realized gain (-1.249387 dBi), with no angular integration."""
    ff = _dipole(theta, phi)
    input_power = 8 * np.pi / (3 * ETA_0)
    if per_frequency:
        input_power = np.array([input_power])

    def integral_is_forbidden(*args, **kwargs):
        pytest.fail("realized gain must not call the radiated-power integral")

    monkeypatch.setattr("rfx.antenna._total_radiated_power", integral_is_forbidden)
    gain = antenna_gain(ff, input_power=input_power)
    expected = np.broadcast_to(0.75 * np.sin(theta)[None, :, None] ** 2, gain.shape)
    np.testing.assert_allclose(gain, expected, rtol=1e-14)
    assert abs(antenna_gain_dB(ff, input_power=input_power).max() - 10 * np.log10(0.75)) < 1e-14
    path = tmp_path / "realized.csv"
    export_radiation_pattern(path, ff, input_power=input_power)
    csv = np.genfromtxt(path, delimiter=",", names=True)
    np.testing.assert_allclose(csv["gain_dBi"],
                               10 * np.log10(np.maximum(expected.ravel(), 1e-30)),
                               rtol=5e-7, atol=5e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("grid", ["closed", "open", "midpoint", "nonuniform", "single"])
def test_valid_sphere_uses_periodic_phi_weights(dtype, grid):
    PHI_ORIGIN_OFFSET_RAD = 0.31
    theta = np.linspace(0, np.pi, 37)
    phi = np.linspace(0, 2 * np.pi, 24, endpoint=grid == "closed")
    if grid == "midpoint":
        theta = (np.arange(37) + 0.5) * np.pi / 37
        phi += PHI_ORIGIN_OFFSET_RAD
    elif grid == "nonuniform":
        theta = np.pi * np.linspace(0, 1, 37) ** 1.3
        phi = 2 * np.pi * np.linspace(0, 1, 24) ** 1.2
    elif grid == "single":
        phi = np.array([0.7])
    theta, phi = theta.astype(dtype), phi.astype(dtype)
    rng = np.random.default_rng(1369)
    shape = (2, len(theta), len(phi))
    et = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
        np.complex64 if dtype == np.float32 else np.complex128)
    ep = et * (0.3 + 0.7j)
    ff = FarFieldResult(et, ep, theta, phi, np.array([3e9, 5e9]))
    power = sum(np.abs(field.astype(np.complex128)) ** 2 for field in (et, ep))

    def periodic_phi_weights(p):
        """A 0/2*pi seam repeat is one direction; one sample is axisymmetric over 2*pi."""
        if len(p) == 1:
            return np.array([2 * np.pi])
        p64 = p.astype(np.float64)
        seam = abs(p64[-1] - p64[0] - 2 * np.pi) < 1e-5
        u = p64[:-1] if seam else p64
        m = len(u)
        w = np.array([((u[i + 1] if i + 1 < m else u[0] + 2 * np.pi)
                       - (u[i - 1] if i > 0 else u[m - 1] - 2 * np.pi)) / 2
                      for i in range(m)])
        if seam:
            w = np.append(w, (p64[0] + 2 * np.pi - p64[-2]) / 2)
            w[0] = (p64[1] - p64[0]) / 2
        return w.astype(p.dtype)

    def integral(u):
        integrand = u * np.sin(theta)[None, :, None]
        dth = np.gradient(theta)
        dph = periodic_phi_weights(phi)
        return np.sum(integrand * dth[None, :, None] * dph[None, None, :], axis=(1, 2))

    intensity = power / (2.0 * ETA_0)
    expected_power = integral(intensity)
    expected_gain = 4.0 * np.pi * intensity / expected_power[:, None, None]
    expected_directivity = 10 * np.log10(4 * np.pi * np.max(power, axis=(1, 2)) / integral(power))
    rtol = 4 * np.finfo(dtype).eps
    np.testing.assert_allclose(_total_radiated_power(ff), expected_power, rtol=rtol)
    np.testing.assert_allclose(antenna_gain(ff), expected_gain, rtol=rtol)
    np.testing.assert_allclose(antenna_gain_dB(ff), 10 * np.log10(expected_gain), rtol=rtol)
    np.testing.assert_allclose(directivity(ff), expected_directivity, rtol=rtol)
    np.testing.assert_allclose(antenna_efficiency(ff, 0.25), expected_power / 0.25, rtol=rtol)


@pytest.mark.parametrize("theta,phi", [
    pytest.param(np.linspace(0.05, np.pi - 0.05, 181), np.array([0.0]), id="polar-gaps"),
    pytest.param(np.array([np.pi / 2]), np.array([0.0]), id="one-theta"),
    pytest.param(np.linspace(0, np.pi, 37),
                 np.arange(23) * 2 * np.pi / 24, id="two-missing-phi-steps"),
])
def test_sphere_coverage_step_limits(theta, phi):
    with pytest.raises(ValueError, match="full-sphere coverage"):
        _total_radiated_power(_dipole(theta, phi))


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("suffix", [".csv", ".csv.gz"])
@pytest.mark.parametrize("error_type", [OSError, TimeoutError])
def test_interrupted_radiation_export_preserves_destination(
    tmp_path, monkeypatch, existing, suffix, error_type,
):
    ff = _dipole(np.linspace(0, np.pi, 5), np.array([0.0]))
    path = tmp_path / ("pattern" + suffix)
    if existing:
        export_radiation_pattern(path, ff)
        before = path.read_bytes()

    save = np.savetxt
    error = error_type("interrupted after first row")
    calls = 0

    def interrupted(destination, rows, **options):
        nonlocal calls
        calls += 1
        save(destination, rows[:1], **options)
        raise error

    monkeypatch.setattr(np, "savetxt", interrupted)
    with pytest.raises(error_type) as caught:
        export_radiation_pattern(path, ff, input_power=1.0)

    assert caught.value is error
    assert calls == 1
    assert list(tmp_path.iterdir()) == ([path] if existing else [])
    if existing:
        assert path.read_bytes() == before
