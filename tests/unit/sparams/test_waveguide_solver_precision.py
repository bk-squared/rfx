"""Solver and field-storage regressions, not S-parameter accuracy tests.

A two-port 40 x 20 mm guide is sampled at 8 and 9 GHz. These short runs
inspect the six field arrays initialized by the real core for every drive,
including reference runs; the S-matrix's complex dtype is not that check.
"""

import rfx.stepping.uniform_loop as uniform_loop
import rfx.stepping.uniform_setup as uniform_setup
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
import rfx.stepping.graded_setup as nonuniform_core
import rfx.sources.waveguide_port as waveguide_port
import rfx.measurement.waveguide_s as _wg_move_waveguide_s
from tests._x64_compat import enable_x64


def _guide(*, precision="float32", solver="yee", nonuniform=False, n_modes=1):
    """Addendum 5f: graded transverse PEC leaves solver/precision guards reachable."""
    sim = Simulation(
        freq_max=12e9,
        domain=(0.09, 0.04, 0.02),
        dx=0.005,
        boundary={"x": "cpml", "y": "pec", "z": "pec"},
        cpml_layers=4,
        precision=precision,
        solver="yee",
        **({"dx_profile": np.full(18, 0.005)} if nonuniform else {}),
    )
    for position, direction, name in (
        (0.015, "+x", "left"), (0.065, "-x", "right"),
    ):
        sim.add_waveguide_port(
            position, direction=direction, n_modes=n_modes,
            freqs=jnp.array([8e9, 9e9], dtype=jnp.float32),
            f0=8.5e9, bandwidth=0.5, name=name,
        )
    sim._solver = solver
    return sim


def _forbid_field_initialization(*args, **kwargs):
    raise AssertionError("Unsupported waveguide input reached field initialization")


def test_float64_waveguide_pole_weights(monkeypatch):
    from rfx import Box
    from rfx.materials.lorentz import drude_pole
    from rfx.model import materials

    captured = []
    original = materials.pole_component_weights

    def capture(*args, **kwargs):
        weights = original(*args, **kwargs)
        assert weights is not None
        assert len(weights) == 3
        for weight in weights:
            assert weight.dtype == np.float64
            assert np.any((np.asarray(weight) > 0) & (np.asarray(weight) < 1))
        captured.append(weights)
        return weights

    monkeypatch.setattr(materials, "pole_component_weights", capture)
    with jax.enable_x64():
        sim = _guide(precision="float64")
        sim.add_material("drude", eps_r=2.,
                         lorentz_poles=[drude_pole(2 * np.pi * 1e9, 1e9)])
        sim.add(Box((.035, .01, .005), (.045, .03, .015)), material="drude")
        result = sim.compute_waveguide_s_matrix(n_steps=4, normalize=False)
        assert np.isfinite(np.asarray(result.s_params)).all()
    assert captured


@pytest.mark.parametrize("precision,x64", [("float64", False)])
def test_nonuniform_precision_still_refused_before_fields(monkeypatch, precision, x64):
    monkeypatch.setattr(nonuniform_core, "init_state", _forbid_field_initialization)
    with enable_x64(x64), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sim = _guide(nonuniform=True, precision=precision)
        with pytest.raises(ValueError, match="Build and run the Simulation"):
            sim.compute_waveguide_s_matrix(n_steps=4, normalize=True)


@pytest.mark.parametrize(
    "normalize,n_modes,expected_runs",
    [
        pytest.param(False, 1, 2, id="single_raw"),
        pytest.param(True, 1, 4, id="single_normalized"),
        pytest.param("flux", 1, 4, id="single_flux"),
        pytest.param(False, 2, 4, id="multi_raw"),
        pytest.param("flux", 2, 8, id="multi_flux"),
    ],
)
@pytest.mark.parametrize(
    "precision,expected_dtype",
    [("float32", np.float32), ("float64", np.float64), ("mixed", np.float16)],
    ids=["float32", "float64", "mixed"],
)
def test_core_field_dtype(monkeypatch, normalize, n_modes, expected_runs,
                          precision, expected_dtype):
    """With x64 on, even explicit float32 frequencies keep extraction precision independent of the core field-storage dtype."""
    initialized = []
    initialize = uniform_setup.init_state
    run = uniform_loop.run
    make_step = uniform_loop.make_core_step
    extract_waves = _wg_move_waveguide_s._s_matrix_port_waves
    expected_record = np.dtype(np.float64)
    expected_complex = np.dtype(np.complex128)

    def observe_run(*args, **kwargs):
        for cfg in kwargs["waveguide_ports"]:
            for name in ("ey_profile", "ez_profile", "hy_profile", "hz_profile",
                         "e_inc_table", "h_inc_table", "u_widths", "v_widths", "aperture_dA"):
                assert getattr(cfg, name).dtype == np.dtype(
                    np.float64 if precision == "float64" else np.float32), name
            for name in ("v_probe_t", "v_ref_t", "i_probe_t", "i_ref_t", "v_inc_t"):
                assert getattr(cfg, name).dtype == expected_record, name
        for monitor in kwargs.get("flux_monitors", ()):
            for name in ("e1_dft", "e2_dft", "h1_dft", "h2_dft"):
                assert getattr(monitor, name).dtype == expected_complex, name
        return run(*args, **kwargs)

    def observe_step(ctx):
        step = make_step(ctx)

        def checked_step(*args, **kwargs):
            result = step(*args, **kwargs)
            for accumulators in result[0].get("flux_monitors", ()):
                assert all(acc.dtype == expected_complex for pair in accumulators for acc in pair)
            return result

        return checked_step

    def observe_waves(*args, **kwargs):
        waves = extract_waves(*args, **kwargs)
        assert all(wave.dtype == expected_complex for wave in waves)
        return waves

    def observe_fields(*args, **kwargs):
        state = initialize(*args, **kwargs)
        dtypes = tuple(getattr(state, name).dtype for name in ("ex", "ey", "ez", "hx", "hy", "hz"))
        initialized.append(dtypes)
        assert all(dtype == np.dtype(expected_dtype) for dtype in dtypes), (
            f"core field dtypes for run {len(initialized)}: {dtypes}; "
            f"precision={precision!r} requires {np.dtype(expected_dtype)}"
        )
        return state

    monkeypatch.setattr(uniform_setup, "init_state", observe_fields)
    monkeypatch.setattr(uniform_loop, "run", observe_run)
    monkeypatch.setattr(uniform_loop, "make_core_step", observe_step)
    monkeypatch.setattr(_wg_move_waveguide_s, "_s_matrix_port_waves", observe_waves)
    try:
        with enable_x64(True), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = _guide(precision=precision, n_modes=n_modes).compute_waveguide_s_matrix(
                n_steps=4, normalize=normalize,
            )
            assert result.s_params.shape == (2 * n_modes, 2 * n_modes, 2)
            assert result.s_params.dtype == expected_complex
        assert len(initialized) == expected_runs
    finally:
        jax.clear_caches()


@pytest.mark.parametrize("precision,x64,expected_dtype", [
    ("float64", True, np.float64),
    ("mixed", False, np.float16),
    ("mixed", True, np.float16),
])
def test_nonuniform_precision_accepted(monkeypatch, precision, x64, expected_dtype):
    initialized = []
    initialize = nonuniform_core.init_state

    def observe(*args, **kwargs):
        state = initialize(*args, **kwargs)
        dtypes = [getattr(state, name).dtype for name in ("ex", "ey", "ez", "hx", "hy", "hz")]
        assert dtypes and all(d == expected_dtype for d in dtypes), dtypes
        initialized.append(dtypes)
        return state

    monkeypatch.setattr(nonuniform_core, "init_state", observe)
    try:
        with enable_x64(x64), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = _guide(nonuniform=True, precision=precision).compute_waveguide_s_matrix(
                n_steps=4, normalize=True)
            assert result.s_params.dtype == (np.complex128 if x64 else np.complex64)
            assert np.isfinite(np.asarray(result.s_params)).all()
        assert len(initialized) == 4
    finally:
        jax.clear_caches()
