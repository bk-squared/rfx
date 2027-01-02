"""Coax two-port derivative gates on a matched lossless through line.

Transmitted power is constant and the electrical length gives the nonzero physical sensitivity.
The derivative is taken forward: it needs the memory of one solve (1.2 GiB), where the reverse
derivative of the 100 mm line needs about 0.08 GiB for each time step. The reverse derivative is
checked on the two-port solve from its voltages here, and through a whole field solve by
``test_coax_end_to_end_ad.py``.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation
from rfx.sources.sources import GaussianPulse
from tests._coax_ad_objective import coax_band_mean_s21_sq
from tests._msl_probe0 import line_s


def test_coax_band_mean_s21_sq_reduction_is_correct():
    """Unit-check the shared reduction on a synthetic S-matrix: correctness
    is independent of which AD gate exercises it.
    The 1e-6 tolerance covers the default complex64 downcast of the complex128 input."""
    n_f = 3
    s21 = np.array([0.9 + 0.1j, 0.7 - 0.2j, 0.5 + 0.0j])
    S = np.zeros((2, 2, n_f), dtype=np.complex128)
    S[1, 0, :] = s21
    got = float(coax_band_mean_s21_sq(jnp.asarray(S)))
    want = float(np.mean(np.abs(s21) ** 2))
    assert abs(got - want) < 1e-6, (got, want)


def _traced_input_param_names(sig: "inspect.Signature") -> set:
    """Matches the naming convention used by every OTHER traced-input
    parameter in this codebase (compute_coaxial_line_reflection's
    eps_scale, compute_waveguide_s_matrix's eps_override/sigma_override):
    a name starting with "eps_"/"sigma_", or an explicit "eps_scale"-style
    design-variable name. Deliberately narrow (field_scale, a plain float
    source-amplitude knob, must NOT match)."""
    return {
        name for name in sig.parameters
        if name.lower().startswith(("eps_", "sigma_")) or name.lower() == "eps_scale"
    }


def test_traced_input_param_predicate_has_a_positive_control():
    """N7 (review fix, carried forward): the predicate in
    ``_traced_input_param_names`` is a name-prefix heuristic -- without a
    positive control, a typo that makes it match NOTHING would let
    ``test_compute_coaxial_two_port_has_a_traced_input_channel`` below pass
    vacuously forever. Prove the matcher is live: the 1-port sibling's own
    ``eps_scale`` parameter MUST match.
    """
    from rfx.api import Simulation as _Simulation

    sig = inspect.signature(_Simulation.compute_coaxial_line_reflection)
    matched = _traced_input_param_names(sig)
    assert "eps_scale" in matched, (
        "the traced-input-parameter predicate did not match "
        "compute_coaxial_line_reflection's own eps_scale -- the matcher "
        "itself is broken"
    )


def test_compute_coaxial_two_port_has_a_traced_input_channel():
    """FLIPPED (was ``test_compute_coaxial_two_port_has_no_traced_input_
    channel``, pinning the ABSENCE of a channel): ``compute_coaxial_two_
    port`` now has an ``eps_scale`` traced-input parameter, mirroring the
    1-port sibling's own design. If a future change removes it, this test
    (and ``tests/unit/autodiff/test_ad_surface_contract.py``'s classification) must be
    updated in the SAME change, not left stale.
    """
    sig = inspect.signature(Simulation.compute_coaxial_two_port)
    traced_input_names = _traced_input_param_names(sig)
    assert "eps_scale" in traced_input_names, (
        f"compute_coaxial_two_port() lost its eps_scale traced-input "
        f"channel (matched names: {traced_input_names!r}) -- this reverts "
        f"issue #489 leg 3; see this module's docstring for the fix that "
        f"added it."
    )


N_STEPS = 1800
FREQ = jnp.asarray([6.0e9, 8.0e9, 10.0e9], dtype=jnp.float32)
PROBE_COUNT = 12
PROBE_START_CELLS = None
PROBE_SPACING_CELLS = None
_FD_H = 2.0e-3
_REL_ERR_THRESHOLD = 0.02
_MIN_FD_ULP_SPAN = 1.0e4
assert _MIN_FD_ULP_SPAN * _REL_ERR_THRESHOLD >= 100.0
_PHASE_ERROR_BAR = 0.0008
_PHASE_GRAD_BAR = 0.0019
_POWER_GRAD_BOUND = 0.00264 * 3


def _fd_ulp_span(f_plus: float, f_minus: float, dtype) -> float:
    ulp = float(np.spacing(np.asarray(abs(0.5 * (f_plus + f_minus)), dtype=dtype)))
    return abs(f_plus - f_minus) / ulp


def _build_small_two_port_sim() -> Simulation:
    sim = Simulation(domain=(0.008, 0.008, 0.100), freq_max=20.0e9, dx=0.0003747405725, boundary="cpml")
    sim.add_coaxial_port(
        (0.004, 0.004, 0.006), face="top", pin_length=5.0e-3,
        waveform=GaussianPulse(f0=8.0e9, bandwidth=1.2),
    )
    return sim


def _two_port(eps_scale=None):
    return _build_small_two_port_sim().compute_coaxial_two_port(
        n_steps=N_STEPS, freqs=FREQ, probe_count=PROBE_COUNT,
        probe_start_cells=PROBE_START_CELLS, probe_spacing_cells=PROBE_SPACING_CELLS,
        eps_scale=eps_scale,
    )


def _band_mean_s21_phase(s):
    return jnp.mean(jnp.unwrap(jnp.angle(s[1, 0, :])))


def _band_mean_s21_sq(eps_scale):
    return coax_band_mean_s21_sq(line_s(_two_port(eps_scale)))


@pytest.fixture(scope="module")
def phase_sensitivity():
    """The matched-line closed forms require S at z_tem / sqrt(eps_scale), since the declared 50 ohm mismatch adds its own eps_scale slope."""
    def objectives(eps):
        s = line_s(_two_port(eps))
        return _band_mean_s21_phase(s), coax_band_mean_s21_sq(s)

    values, slopes = jax.jvp(objectives, (jnp.float32(1.0),), (jnp.float32(1.0),))
    return float(values[0]), float(slopes[0]), float(slopes[1])


def _closed_form(result):
    """The closed form is the eps_scale = 1 matched line between the top and bottom feed planes."""
    from rfx.sources.coaxial_port import PTFE_EPS_R
    from rfx.core.yee import EPS_0, MU_0

    length = abs(float(np.diff(result.reference_planes)[0]))
    beta = 2 * np.pi * np.asarray(FREQ, dtype=np.float64) * np.sqrt(PTFE_EPS_R) * np.sqrt(EPS_0 * MU_0)
    phase = -beta * length
    return phase, float(np.mean(phase / 2.0))


@pytest.mark.slow_physics
def test_compute_coaxial_two_port_ad_grad_finite_and_fd_consistent(phase_sensitivity):
    """The TEM fix removed spurious loss, making the old power objective flat.
    A relative AD/FD comparison then measured residual noise rather than AD
    accuracy; unwrapped transmission phase has the known nonzero line derivative.
    The power-gradient bound is three times the rounded earlier measured residual derivative of 0.00263521.
    """
    try:
        from jax import enable_x64
    except ImportError:
        from tests._x64_compat import enable_x64

    value, g_ad, g_power = phase_sensitivity
    assert np.all(np.isfinite([value, g_ad, g_power]))
    with enable_x64():
        fp = _band_mean_s21_phase(line_s(_two_port(jnp.float32(1 + _FD_H))))
        fm = _band_mean_s21_phase(line_s(_two_port(jnp.float32(1 - _FD_H))))
        assert fp.dtype == fm.dtype == jnp.float64
        fp, fm = float(fp), float(fm)
    assert _fd_ulp_span(fp, fm, np.float64) >= _MIN_FD_ULP_SPAN
    g_fd = (fp - fm) / (2 * _FD_H)
    assert np.isfinite(g_fd) and g_fd != 0
    rel = abs(g_ad - g_fd) / abs(g_fd)
    print(f"phase AD={g_ad:.10g}, FD={g_fd:.10g}, relative error={rel:.6g}; power AD={g_power:.10g}")
    assert rel <= _REL_ERR_THRESHOLD
    concrete = _two_port()
    exact_phase, exact_grad = _closed_form(concrete)
    phase_error = np.max(np.abs(np.angle(np.asarray(line_s(concrete))[1, 0] * np.exp(-1j * exact_phase))
                                / exact_phase))
    print(f"planes={concrete.reference_planes}, mesh phase error={phase_error:.6g}, exact gradient={exact_grad:.10g}")
    assert phase_error <= _PHASE_ERROR_BAR
    assert abs(g_ad - exact_grad) / abs(exact_grad) <= _PHASE_GRAD_BAR
    assert abs(g_power) <= _POWER_GRAD_BOUND


@pytest.mark.slow_physics
def test_coax_two_port_eps_scale_unity_matches_concrete_path(phase_sensitivity):
    """The TEM fix drove S22 near zero, where its phase is ill-conditioned.
    The old phase gate amplified tiny complex reassociation errors instead of
    measuring path equivalence; column-normalized complex errors remain meaningful.
    Equal forward values alone cannot detect stop_gradient. The record is too short for the settling check to judge.
    """
    a, b = _two_port(), _two_port(jnp.float32(1.0))
    assert a.status == "undetermined" and b.status == "differentiable"
    sa, sb = np.asarray(a.s_params), np.asarray(b.s_params)
    assert np.all(np.isfinite(sa)) and np.all(np.isfinite(sb))
    scale = np.max(np.abs(sa), axis=0, keepdims=True)
    assert np.all(scale > 0)
    error = np.abs(sb - sa) / scale
    print(f"column-normalized complex error: {error}; maximum={np.max(error):.10g}")
    assert np.all(error <= 1.0e-4)
    _, exact_grad = _closed_form(a)
    assert abs(phase_sensitivity[1] - exact_grad) / abs(exact_grad) <= _PHASE_GRAD_BAR


def test_reverse_derivative_of_the_two_port_solve_meets_the_forward_one():
    """Voltages of a 50 ohm line with a small loss, driven from either end, at the size the field solve gives."""
    from rfx.sparams.coax import _assemble_coaxial_two_port_from_voltages

    z_bot, z_top = 0.004 + 0.001 * np.arange(12), 0.085 + 0.001 * np.arange(12)

    def objective(scale):
        gamma = 0.5 + 2j * jnp.pi * FREQ * jnp.sqrt(2.1 * scale) / 299792458.0
        waves = [[5e-7 * jnp.exp(-gamma * jnp.asarray(d)[:, None]) for d in pair]
                 for pair in ((0.1 - z_bot, 0.1 - z_top), (z_bot, z_top))]
        s = _assemble_coaxial_two_port_from_voltages(
            z_planes_bot_m=z_bot, z_planes_top_m=z_top, ref_bot_m=z_bot[0], ref_top_m=z_top[-1],
            v_bot_by_drive=jnp.stack([w[0] for w in waves]), v_top_by_drive=jnp.stack([w[1] for w in waves]),
            cond_warn=1e3, _prefer_jnp=True)[0]
        return jnp.stack([jnp.mean(jnp.real(s[1, 0])), jnp.mean(jnp.imag(s[1, 0])), coax_band_mean_s21_sq(s)])

    one = jnp.float32(1.0)
    values, forward = jax.jvp(objective, (one,), (one,))
    reverse = jax.jacrev(objective)(one)
    length = z_top[-1] - z_bot[0]
    exact = np.mean(np.exp(-(0.5 + 2j * np.pi * np.asarray(FREQ) * 2.1**0.5 / 299792458.0) * length))
    assert abs(complex(values[0], values[1]) - exact) <= 1e-4
    np.testing.assert_allclose(np.asarray(reverse), np.asarray(forward), rtol=0, atol=1e-3 * np.max(np.abs(forward)))
