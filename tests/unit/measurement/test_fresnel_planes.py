"""Complex plane projections and magnitude-only Fresnel extraction."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.probes import (
    extract_fresnel_coefficient,
    extract_fresnel_from_planes,
    init_dft_plane_probe,
    update_dft_plane_probe,
)


@pytest.mark.parametrize("angle,expected", [(30., 1.75-.25j), (-30., -.25-.75j), (0., 1.+2.j)])
def test_quarter_period_line(angle, expected):
    line = np.array([1+2j, 3-1j, -2+4j, 2+3j])
    f = 5e9
    value = extract_fresnel_coefficient(line, angle, 299792458. / (2*f), f)
    assert value == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("axis", ["y", "z"])
def test_signed_orders_of_real_plane_with_offset_crop(axis):
    f, steps = 2.**30, 64
    dt, h = 1/(32*f), 299792458. / (8*f)
    shape = (2, 22, 7) if axis == "y" else (2, 7, 22)
    region = (4, 20, 1, 5) if axis == "y" else (1, 5, 4, 20)
    component = "ez" if axis == "y" else "ey"
    probe = init_dft_plane_probe(0, 1, component, jnp.array([f]), shape, region=region)
    plus, minus, uniform = .75+.5j, .125-.25j, -.0625+.125j
    delay = np.arange(22) / 16
    for n in range(1, steps+1):
        line = np.real(plus * np.exp(2j*np.pi*(n/32 - delay))
                       + minus * np.exp(2j*np.pi*(n/32 + delay))
                       + uniform * np.exp(2j*np.pi*n/32))
        plane = line[:, None] if axis == "y" else line[None, :]
        field = jnp.broadcast_to(jnp.asarray(plane, jnp.float32), shape)
        state = SimpleNamespace(step=n, **{component: field})
        probe = update_dft_plane_probe(probe, state, dt)

    data = probe.accumulator[0]
    row = data[:, 0] if axis == "y" else data[0, :]
    for crop in (data, row):
        for angle, expected in [(30., -1j*plus), (-30., 1j*minus), (0., uniform)]:
            value = extract_fresnel_coefficient(crop, angle, h, f, axis=axis)
            assert 2*value/(steps*dt) == pytest.approx(expected, abs=2e-6)


def test_normal_projection_is_the_complex_mean():
    plane = np.array([[3+5j, -2j, 6j], [-5+2j, 1j, 8-3j]], dtype=np.complex64)
    for axis in ("y", "z"):
        actual = extract_fresnel_coefficient(plane, 0., .001, 5e9, axis=axis)
        assert actual == pytest.approx(plane.mean(), abs=2e-6)
    with pytest.raises(ValueError, match="1D or 2D"):
        extract_fresnel_coefficient(plane[None], 30., .001, 5e9)


@pytest.mark.parametrize(
    "method, count", [("best_aligned", 6), ("bright_min", 9), ("median", 6)]
)
@pytest.mark.parametrize("dim", [0.0, 1e-7])
def test_fresnel_ignores_unlit_cells(method, count, dim):
    inc = np.ones((1, 10, 2), dtype=complex)
    inc[:, :count] = dim
    scat = np.zeros_like(inc)
    scat[:, count:] = 0.3j
    result = extract_fresnel_from_planes(scat, inc, np.array([1e9]), method=method)
    assert result == pytest.approx(0.3)


@pytest.mark.parametrize("band", [None, (1e9, 2e9)])
def test_fresnel_refuses_dark_plane(band):
    dark = np.zeros((1, 4, 2), dtype=complex)
    with pytest.raises(ValueError, match="incident power"):
        extract_fresnel_from_planes(dark, dark, np.array([1e9]), freq_range=band)


@pytest.mark.parametrize("method, expected", [("best_aligned", 0.3), ("bright_min", 0.4)])
def test_fresnel_retains_power_percentiles(method, expected):
    inc = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]])
    scat = np.array([[0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.2, 2.4]])
    result = extract_fresnel_from_planes(scat, inc, np.array([1e9]), method=method)
    assert result == pytest.approx(expected)


def test_fresnel_averages_only_illuminated_bins_at_small_scale():
    inc = np.array([[1e-32, 0.0], [0.0, 1e-32]], dtype=np.complex64)
    result = extract_fresnel_from_planes(0.3j * inc, inc, np.array([1e9, 2e9]))
    assert result == pytest.approx(0.3)
