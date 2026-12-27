"""constant_loss_tangent holds a datasheet loss tangent and eps' over a band."""

import jax
import numpy as np
import pytest

import rfx
from rfx.errors import RfxRefusal
from rfx.material_fit import constant_loss_tangent, eval_debye

CASES = [
    (4.04, 0.021, 2e9, (2e9, 5e9)),
    (4.04, 0.021, 2e9, (1e9, 40e9)),
    (2.2, 0.0009, 10e9, (1e9, 40e9)),
    (4.0, 0.1, 5e9, (1e9, 20e9)),
    (2.2, 0.001, 10e9, (4e9, 14e9)),
]


def _closed_form(freqs, eps_r, tan_delta, f_ref):
    gamma = np.arctan(tan_delta) / np.pi
    eps_real = eps_r * (freqs / f_ref) ** (-2 * gamma)
    return eps_real - 1j * eps_real * tan_delta


@pytest.mark.parametrize("eps_r,tan_delta,f_ref,band", CASES)
def test_loss_tangent_and_eps_real_over_the_band(eps_r, tan_delta, f_ref, band):
    result = constant_loss_tangent(eps_r, tan_delta, f_ref=f_ref, band=band)
    assert result.eps_inf >= 1.0
    assert result.poles and all(p.delta_eps > 0 and p.tau > 0 for p in result.poles)
    relaxation = [1 / (2 * np.pi * p.tau) for p in result.poles]
    assert min(relaxation) < band[0] and max(relaxation) > band[1]
    freqs = np.geomspace(band[0], band[1], 4001)
    fitted = eval_debye(freqs, result.eps_inf, result.poles)
    expected = _closed_form(freqs, eps_r, tan_delta, f_ref)
    fitted_tan_delta = -fitted.imag / fitted.real
    assert np.max(np.abs(fitted_tan_delta / tan_delta - 1)) <= 0.01
    assert np.max(np.abs(fitted.real / expected.real - 1)) <= 0.005
    norm = np.sqrt(np.mean(np.abs(expected) ** 2))
    assert result.fit_error < 0.005 * np.sqrt(2) * np.max(np.abs(expected)) / norm


def test_eps_real_follows_the_kramers_kronig_slope_not_a_constant():
    result = constant_loss_tangent(4.04, 0.021, f_ref=2e9, band=(2e9, 5e9))
    lo, hi = eval_debye(np.array([2e9, 5e9]), result.eps_inf, result.poles).real
    gamma = np.arctan(0.021) / np.pi
    assert abs(lo / 4.04 - 1) <= 0.005
    assert abs((hi / lo) / 2.5 ** (-2 * gamma) - 1) <= 0.005
    assert hi < lo * (1 - 0.004)


def test_public_name():
    assert rfx.constant_loss_tangent is constant_loss_tangent


@pytest.mark.parametrize("kwargs,message", [
    (dict(eps_r=4.0, tan_delta=0.0, f_ref=1e9, band=(1e9, 2e9)), "tan_delta=0 must be greater than 0; for a lossless dielectric use add_material"),
    (dict(eps_r=4.0, tan_delta=-0.01, f_ref=1e9, band=(1e9, 2e9)), "tan_delta=-0.01 must be greater than 0"),
    (dict(eps_r=4.0, tan_delta=float("nan"), f_ref=1e9, band=(1e9, 2e9)), "tan_delta=nan"),
    (dict(eps_r=0.5, tan_delta=0.01, f_ref=1e9, band=(1e9, 2e9)), "eps_r=0.5 must be at least 1"),
    (dict(eps_r=4.0, tan_delta=0.01, f_ref=0.0, band=(1e9, 2e9)), "f_ref=0 Hz must be greater than 0"),
    (dict(eps_r=4.0, tan_delta=0.01, f_ref=1e9, band=(5e9, 2e9)), "must satisfy 0 < f_lo < f_hi"),
    (dict(eps_r=4.0, tan_delta=0.01, f_ref=1e9, band=(0.0, 2e9)), "must satisfy 0 < f_lo < f_hi"),
    (dict(eps_r=4.0, tan_delta=0.01, f_ref=1e9, band=2e9), "band must be a pair"),
])
def test_refusals_name_the_argument(kwargs, message):
    with pytest.raises(RfxRefusal, match=message.replace("(", r"\(").replace(")", r"\)")):
        constant_loss_tangent(**kwargs)


@pytest.mark.parametrize("eps_r,tan_delta,f_ref,band", [
    (1.0, 0.5, 1e9, (1e9, 1e11)),
    (1.1, 0.1, 1e9, (1e9, 40e9)),
])
def test_refuses_a_target_a_debye_medium_cannot_meet(eps_r, tan_delta, f_ref, band):
    with pytest.raises(RfxRefusal, match="misses its tolerance.*narrow the band"):
        constant_loss_tangent(eps_r, tan_delta, f_ref=f_ref, band=band)


@pytest.mark.parametrize("call,name", [
    (lambda t: constant_loss_tangent(4.0, t, f_ref=1e9, band=(1e9, 2e9)), "tan_delta"),
    (lambda t: constant_loss_tangent(t, 0.01, f_ref=1e9, band=(1e9, 2e9)), "eps_r"),
    (lambda t: constant_loss_tangent(4.0, 0.01, f_ref=t, band=(1e9, 2e9)), "f_ref"),
    (lambda t: constant_loss_tangent(4.0, 0.01, f_ref=1e9, band=(t, 2e9)), "band"),
])
def test_refuses_a_traced_argument_by_name(call, name):
    with pytest.raises(RfxRefusal, match=f"received a traced {name}: the fit runs on the host"):
        jax.jit(call)(1e9 if name in ("f_ref", "band") else 0.01 if name == "tan_delta" else 4.0)
