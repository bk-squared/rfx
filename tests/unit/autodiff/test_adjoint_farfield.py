"""#1439 G1–G4: public forward references, settling first, then reciprocity.

All long solves are slow; the small local transpose/source gate is always on.
Measurements are JUnit properties, including every attempted reference length.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import gc
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, gradient_record_length_witness
from rfx.core.yee import MU_0
from rfx.optimize_objectives import maximize_directivity
from rfx.measurement.farfield import (
    NTFFBox, accumulate_ntff, init_ntff_data, compute_far_field_jax,
)
from tests._x64_compat import enable_x64
from tests.unit.autodiff.test_reciprocity_adjoint import fixture, errors
from tests.unit.autodiff.test_design_box_tape import BOX_LO, BOX_HI, F0

FIELDS = ("ex", "ey", "ez", "hx", "hy", "hz")
CASES = [("h", "face_centre"), ("ntff", "face_centre"), ("ntff", "node")]


@contextmanager
def collocation_mode(mode):
    import rfx.farfield as farfield
    original = farfield.make_ntff_box
    def make(*args, **kwargs):
        return original(*args, **{**kwargs, "collocation": mode})
    with patch.object(farfield, "make_ntff_box", make):
        yield


def scene(kind, precision, lossy):
    sim, eps = fixture(precision, point=False)
    if lossy:
        sim.add_material("background_loss", eps_r=1., sigma=0.2)
        sim.add(Box((-1., -1., -1.), (1., 1., 1.)), material="background_loss")
    if kind == "h":
        sim._dft_planes[0] = replace(sim._dft_planes[0], component="hy")
    else:
        sim._dft_planes.clear()
        sim.add_ntff_box((4e-3, 4e-3, 4e-3), (20e-3, 16e-3, 12e-3),
                         freqs=np.array([0.8*F0, 1.05*F0]))
    return sim, eps


def negative_log_directivity_by_bin(result, theta_target=np.pi/2, phi_target=0.):
    """The per-bin terms whose mean is ``maximize_directivity`` at its defaults."""
    from rfx._radiated_power import integrate_radiated_power
    from rfx.measurement.farfield import compute_far_field
    sphere_theta, sphere_phi = np.linspace(0., np.pi, 37), np.linspace(0., 2*np.pi, 73)
    target = compute_far_field(result.ntff_data, result.ntff_box, result.grid,
                               np.array([theta_target]), np.array([phi_target]))
    u = jnp.abs(target.E_theta[:, 0, 0])**2 + jnp.abs(target.E_phi[:, 0, 0])**2
    sphere = compute_far_field(result.ntff_data, result.ntff_box, result.grid, sphere_theta, sphere_phi)
    power = integrate_radiated_power(jnp.abs(sphere.E_theta)**2 + jnp.abs(sphere.E_phi)**2,
                                     sphere_theta, sphere_phi, jax_trapezoid=True)
    return jnp.log(jnp.maximum(power, 1e-37)) - jnp.log(jnp.maximum(u, 1e-37))


def loss_function(sim, kind, mode, objective="quotient", by_bin=False):
    directivity_objective = (maximize_directivity(theta_target=np.pi/2, phi_target=0.)
                            if objective == "maximize_directivity" else None)
    def loss(eps, steps):
        result = sim.forward(design_box=(BOX_LO, BOX_HI), design_eps_override=eps,
                             n_steps=steps, checkpoint_segments=8,
                             gradient=mode, skip_preflight=True)
        if kind == "h":
            spectrum = result.dft_planes["out"].accumulator / result.dt
            weights = jnp.arange(spectrum.size).reshape(spectrum.shape) + 1
            terms = weights * jnp.abs(spectrum)**2
            return jnp.sum(terms, axis=(1, 2)) if by_bin else jnp.sum(terms)
        if directivity_objective is not None:
            return negative_log_directivity_by_bin(result) if by_bin else directivity_objective(result)
        theta = jnp.array([np.pi/6, np.pi/2, 5*np.pi/6])
        phi = jnp.arange(8) * (2*np.pi/8)
        ff = compute_far_field_jax(result.ntff_data, result.ntff_box,
                                   result.grid, theta, phi)
        intensity = jnp.abs(ff.E_theta)**2 + jnp.abs(ff.E_phi)**2
        power = jnp.sum(intensity * jnp.sin(theta)[None, :, None], axis=(1, 2))
        power = power * (np.pi/3) * (2*np.pi/8)
        directivity = 4*np.pi*intensity[:, :, 0] / power[:, None]
        terms = directivity * jnp.array([[1., 2., 4.], [3., 1., 2.]])
        return jnp.sum(terms, axis=1) if by_bin else jnp.sum(terms)
    return loss


def settled_reference(loss, eps, record_property):
    """Lengthen the comparator before admitting any adjoint comparison."""
    steps = 2400
    grad = jax.jit(jax.grad(loss), static_argnums=1)
    reference = grad(eps, steps)
    for _ in range(4):
        doubled = grad(eps, 2*steps)
        move = errors(doubled, reference)[0]
        record_property(f"reference_{steps}_{2*steps}", move)
        assert np.isfinite(move) and np.max(np.abs(reference)) > 0
        if move <= 1e-8:
            record_property("record_steps", steps)
            record_property("reference_move", move)
            return steps, reference
        steps *= 2
        reference = doubled
    pytest.fail("reference has not settled to 1e-8; no adjoint verdict is valid")


@pytest.mark.slow
@pytest.mark.parametrize("kind,collocation", CASES)
@pytest.mark.parametrize("lossy", [False, True])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_g1_g2_g3_g4(kind, collocation, lossy, precision, record_property):
    """Host materialization before leaving the float64 scope preserves the settled comparator precision for float32 cases."""
    start = time.monotonic()
    objective = ("maximize_directivity" if precision == "float32" and kind == "ntff"
                 else "quotient")
    record_property("objective", objective)
    record_property("gate", "G3" if precision == "float32" else "G1" if kind == "h" else "G2")
    with enable_x64() if precision == "float64" else nullcontext():
        with collocation_mode(collocation):
            with enable_x64():
                reference_sim, reference_eps = scene(kind, "float64", lossy)
                reference_loss = loss_function(reference_sim, kind, "autodiff", objective)
                steps, reference = settled_reference(reference_loss, reference_eps, record_property)
                reference = np.asarray(reference)
            record_property("reference_precision", str(reference.dtype))
            sim, eps = scene(kind, precision, lossy)
            adjoint_loss = loss_function(sim, kind, "adjoint", objective)
            actual = jax.jit(jax.grad(adjoint_loss), static_argnums=1)(eps, steps)
            error = errors(actual, reference)[0]
            record_property("gradient_error", error)
            assert error <= (1e-5 if precision == "float64" else 1e-4), "G1/G2/G3 gradient agreement"
            by_bin = loss_function(sim, kind, "adjoint", objective, by_bin=True)
            if objective == "maximize_directivity":
                np.testing.assert_allclose(float(jnp.mean(by_bin(eps, steps))),
                                           float(adjoint_loss(eps, steps)), rtol=1e-5)
            witness = gradient_record_length_witness(
                by_bin, eps, steps, tol=1e-2, factor=2.0)
            record_property("witness_norm_by_bin", np.asarray(witness.rel_by_bin).tolist())
            record_property("witness_leaf_by_bin",
                            {k: np.asarray(v).tolist() for k, v in witness.leaf_rel_by_bin.items()})
            record_property("witness_worst", witness.worst)
            assert np.asarray(witness.rel_by_bin).shape == (2,), "one verdict per frequency bin"
            assert witness.passed, "G4 record-length witness, per bin and leaf"
    record_property("seconds", time.monotonic() - start)
    jax.clear_caches()
    gc.collect()


def test_local_transpose_and_magnetic_sources(record_property):
    """Full-grid production VJP is an independent oracle for cropped targets.

    The source assertion independently Fourier-transforms actual AFTER_H
    increments at their integer-step stamps; neither expected result uses a
    new helper. Nonzero compensation cotangents must be immaterial.
    """
    from rfx.measurement.adjoint_targets import ntff_target_spectra
    from rfx.stepping.adjoint_monitors import magnetic_wavelet_hook
    start = time.monotonic()
    with enable_x64():
        rng = np.random.default_rng(1439)
        shape = (7, 8, 9)
        fields = tuple(jnp.asarray(rng.normal(size=shape)) for _ in FIELDS)
        for centre in (False, True):
            box = NTFFBox(2, 5, 2, 6, 2, 7, np.zeros(2), face_centre=centre)
            empty = init_ntff_data(box, field_dtype=jnp.float64)
            bar = jax.tree.map(lambda a: jnp.asarray(
                rng.normal(size=a.shape) + 1j*rng.normal(size=a.shape)), empty)
            electric, magnetic = ntff_target_spectra(box, bar, jnp.float64)
            actual = {c: jnp.zeros((2,)+shape, jnp.complex128) for c in FIELDS}
            for c, slot, target in electric + magnetic:
                assert min(target.shape[1:]) <= 2, "transpose must stay on face slabs"
                actual[c] = actual[c].at[(slice(None),)+slot].add(target)
            def increment(*values):
                return accumulate_ntff(empty, SimpleNamespace(**dict(zip(FIELDS, values))), box, 1., 0)
            _, pullback = jax.vjp(increment, *fields)
            for f in range(2):
                selected = jax.tree.map(lambda a: jnp.zeros_like(a).at[f].set(a[f]), bar)
                for part in (jnp.real, jnp.imag):
                    expected = pullback(jax.tree.map(lambda a: part(a).astype(a.dtype), selected))
                    for c, ref in zip(FIELDS, expected):
                        np.testing.assert_allclose(part(actual[c][f]), ref, rtol=1e-13, atol=1e-13)
        freqs = jnp.array([.063, .078])
        target = jnp.array([1+2j, -2+.3j])[:, None, None]
        ctx = SimpleNamespace(dt=1., materials=SimpleNamespace(
            components=SimpleNamespace(mu_update=(2., 3., 5.))))
        assert len(set(ctx.materials.components.mu_update)) == 3 and all(mu != 1. for mu in ctx.materials.components.mu_update), 'Distinct nonunit permeabilities must distinguish the magnetic edge coefficient'
        slot = (1, slice(1, 2), slice(1, 2))
        hook = magnetic_wavelet_hook(ctx, [("hy", slot, target)], freqs, 128, jnp.float64)
        def sample(n):
            from rfx.core.yee import FDTDState
            state = FDTDState(*(jnp.zeros((3, 3, 3)) for _ in FIELDS), step=jnp.int32(0))
            frame = SimpleNamespace(st=state, step_idx=n)
            hook(frame)
            return frame.st.hy[1, 1, 1]
        n = jnp.arange(128)
        wave = jax.vmap(sample)(n)
        actual = jnp.exp(-2j*jnp.pi*freqs[:, None]*(n+1)) @ wave
        expected = -target[:, 0, 0] * jnp.exp(-1j*jnp.pi*freqs) / (3*MU_0)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-6)
        for kind in ("h", "ntff"):
            sim, eps = scene(kind, "float64", False)
            loss = loss_function(sim, kind, "adjoint")
            abstract = jax.eval_shape(jax.grad(lambda e: loss(e, 256)), eps)
            assert abstract.shape == eps.shape
    record_property("seconds", time.monotonic()-start)
