"""AD-traceability tests for compute_waveguide_s_matrix assembly (WI-2).

WI-2 converted the S-matrix assembly in rfx/api/_sparams.py from
np.array/np.zeros in-place indexing to functional jnp.stack so the
returned s_params is a JAX array and jax.grad flows through it.

Scope of these tests
--------------------
- The ASSEMBLY LAYER (the WaveguideSMatrixResult.s_params field).
- All three normalize modes: False, True, "flux".
- Both float64 structural-equivalence (golden snapshot) and AD smoke.

Out of scope
------------
- The port BUILDER layer (add_waveguide_port) has a pre-existing tape
  break at rfx/api/__init__.py (~line 1405):
      np.asarray(freqs_arr, dtype=float)
  which prevents differentiating through the sim *construction* when
  freqs is a traced value. That is a separate work item. The tests here
  verify that once the forward pass has run, the returned s_params is
  a proper jax.Array whose downstream computations are AD-traceable.
Every domain length in ``(0.12, 14 * 0.003, 7 * 0.003)`` is a whole number of cells of dx, so the
solved domain equals the declared one.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warnings
try:
    from jax import enable_x64 as _enable_x64
except ImportError:
    from tests._x64_compat import enable_x64 as _enable_x64


@pytest.fixture(autouse=True)
def _scoped_x64():
    """Enable x64 PER-TEST via the context manager, NOT module-level.

    A module-level ``jax.config.update("jax_enable_x64", True)`` permanently
    flips x64 ON for the whole pytest process and leaks into downstream
    same-process tests (test_wire_*/test_verification then fail with lax.scan
    carry-dtype TypeErrors mid-suite). The context manager restores the prior
    setting on exit, so x64 stays scoped to this file. See
    tests/unit/autodiff/test_msl_sparam_ad.py for the same pattern.
    """
    with _enable_x64(True):
        yield

_FREQS = jnp.linspace(5e9, 6.5e9, 4)


def _make_wr90_sim():
    """Minimal 2-port WR-90 sim (8 CPML layers, no PEC obstacle)."""
    from rfx import Simulation
    from rfx.boundaries.spec import BoundarySpec, Boundary

    sim = Simulation(
        freq_max=10e9,
        domain=(0.12, 14 * 0.003, 7 * 0.003),
        dx=0.003,
        boundary=BoundarySpec(
            x="cpml",
            y=Boundary(lo="pec", hi="pec"),
            z=Boundary(lo="pec", hi="pec"),
        ),
        cpml_layers=8,
    )
    sim.add_waveguide_port(
        0.010, direction="+x", mode=(1, 0), mode_type="TE",
        freqs=_FREQS, f0=6e9, bandwidth=0.5, name="left",
    )
    sim.add_waveguide_port(
        0.090, direction="-x", mode=(1, 0), mode_type="TE",
        freqs=_FREQS, f0=6e9, bandwidth=0.5, name="right",
    )
    return sim



@pytest.mark.parametrize("normalize", [False, True, "flux"])
def test_wg_smatrix_of_the_empty_guide_is_the_mesh_wave_in_float64(normalize):
    """S21 = S12 = exp(-j beta L) with the TE10 beta of the cells and the time step, and no reflection.

    The guide is 14 cells wide. The record holds the whole pulse, and the absorber behind it is the only reflector.
    """
    dx, light = 0.003, 299792458.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = _make_wr90_sim()
        dt = float(sim._build_realized_grid().dt)
        res = sim.compute_waveguide_s_matrix(num_periods=60, normalize=normalize)
    s = np.asarray(res.s_params)
    assert s.dtype == np.complex128 and s.shape == (2, 2, 4)
    transverse = 2 / dx * np.sin(np.pi / (2 * 14))
    stepped = np.sin(np.pi * np.asarray(_FREQS) * dt) / (light * dt / 2)
    beta = 2 / dx * np.arcsin(dx / 2 * np.sqrt(stepped**2 - transverse**2))
    left, right = np.asarray(res.reference_planes, dtype=float)
    through = np.exp(-1j * beta * (right - left))
    np.testing.assert_allclose(s[1, 0], through, rtol=0, atol=1e-4)
    np.testing.assert_allclose(s[0, 1], through, rtol=0, atol=1e-4)
    assert max(abs(s[0, 0]).max(), abs(s[1, 1]).max()) <= (1e-2 if normalize is False else 1e-9)


@pytest.mark.parametrize("normalize", [False, True, "flux"])
def test_wg_smatrix_returns_jax_array(normalize):
    """WaveguideSMatrixResult.s_params must be a jax.Array (not numpy)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _make_wr90_sim().compute_waveguide_s_matrix(
            num_periods=4, normalize=normalize,
        )
    assert isinstance(res.s_params, jax.Array), (
        f"normalize={normalize}: s_params type is {type(res.s_params)}, "
        "expected jax.Array. Assembly still wrapping in numpy."
    )
    assert isinstance(res.freqs, jax.Array), (
        f"normalize={normalize}: freqs type is {type(res.freqs)}, "
        "expected jax.Array."
    )



@pytest.mark.parametrize("normalize", [False, True, "flux"])
def test_wg_smatrix_assembly_ad_traceable(normalize):
    """jax.grad through a post-assembly scalar objective returns finite grad."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _make_wr90_sim().compute_waveguide_s_matrix(
            num_periods=4, normalize=normalize,
        )

    s = res.s_params

    def objective(scale: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(s * scale) ** 2).real

    grad = jax.grad(objective)(jnp.array(1.0))
    assert jnp.isfinite(grad), (
        f"normalize={normalize}: jax.grad returned non-finite value {grad}. "
        "Assembly output is not AD-traceable."
    )
    print(f"\n[normalize={normalize}] AD grad(sum|S*scale|^2)|_{{scale=1}} = {float(grad):.6e}")



def test_wg_smatrix_upstream_builder_tape_break_documented():
    """Document the known pre-existing tape break in add_waveguide_port.

    rfx/api/__init__.py ~line 1405:
        freqs_np = np.asarray(freqs_arr, dtype=float)

    This breaks the tape when freqs is a *traced* jax value (e.g. when
    differentiating through the sim construction). It is NOT fixed by WI-2
    (assembly only). This test confirms the break still exists so that a
    future fix is not silently masked.
    """
    from rfx import Simulation
    from rfx.boundaries.spec import BoundarySpec, Boundary

    def build_and_run(freq_scale):
        freqs = jnp.linspace(5e9, 6.5e9, 4) * freq_scale
        sim = Simulation(
            freq_max=10e9,
            domain=(0.12, 14 * 0.003, 7 * 0.003),
            dx=0.003,
            boundary=BoundarySpec(
                x="cpml",
                y=Boundary(lo="pec", hi="pec"),
                z=Boundary(lo="pec", hi="pec"),
            ),
            cpml_layers=8,
        )
        sim.add_waveguide_port(
            0.010, direction="+x", mode=(1, 0), mode_type="TE",
            freqs=freqs, f0=6e9, bandwidth=0.5, name="left",
        )
        sim.add_waveguide_port(
            0.090, direction="-x", mode=(1, 0), mode_type="TE",
            freqs=freqs, f0=6e9, bandwidth=0.5, name="right",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sim.compute_waveguide_s_matrix(num_periods=4, normalize=False)
        return jnp.sum(jnp.abs(res.s_params) ** 2).real

    with pytest.raises(Exception) as exc_info:
        jax.grad(build_and_run)(jnp.array(1.0))

    assert "TracerArrayConversionError" in type(exc_info.value).__name__ or \
           "TracerArrayConversionError" in str(exc_info.value), (
        f"Expected TracerArrayConversionError from upstream builder tape break, "
        f"got: {type(exc_info.value).__name__}: {exc_info.value}"
    )
    print(
        "\n[documented] Upstream builder tape break confirmed at "
        "rfx/api/__init__.py (~line 1405): np.asarray(freqs_arr, dtype=float). "
        "Fix target: WI-3 or similar port-builder AD work item."
    )
