"""Flux through a plane beside a pinned plate, differentiated in the stretch of the mesh."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.probes.probes import flux_spectrum
from tests.unit.autodiff.test_ntff_traced_far_field import DX, FREQS, scene


def _build(delta, case, regional):
    sim = scene(delta, case)
    window = dict(size=(16*DX, 16*DX), center=(14*DX, 14*DX)) if regional else {}
    for axis, at in (("x", 26*DX), ("y", 22*DX)):
        sim.add_flux_monitor(axis=axis, coordinate=at, freqs=FREQS, name=axis, **window)
    return sim


def _flux(delta, case, regional, steps=1200):
    out = _build(delta, case, regional).forward(n_steps=steps, skip_preflight=True)
    return jnp.stack([flux_spectrum(out.flux_monitors[axis]) for axis in "xy"])


@pytest.fixture
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("case", ["a", "c"])
def test_the_traced_derivative_meets_the_difference(case, regional, x64):
    """The x plane lies past the cells that move, and the y plane crosses them.

    Both steps of the difference are formed on concrete meshes. They agree with each other
    to 1e-3 of the largest derivative, so the difference is good enough to judge by 1e-2."""
    value, slope = jax.jvp(lambda d: _flux(d, case, regional), (0.,), (1.,))
    concrete = np.asarray(_flux(0., case, regional))
    coarse, fine = ((np.asarray(_flux(h*DX, case, regional)) - np.asarray(_flux(-h*DX, case, regional)))/(2*h*DX)
                    for h in (.02, .01))
    peak = abs(fine).max(axis=1, keepdims=True)
    print("\ncase", case, "region" if regional else "plane")
    print("traced over flux, per DX", (np.asarray(slope)*DX/concrete).tolist())
    print("difference over flux, per DX", (fine*DX/concrete).tolist())
    print("traced against difference", (abs(np.asarray(slope)-fine)/peak).tolist())
    assert np.all(abs(coarse-fine) <= 1e-3*peak)
    assert np.all(abs(np.asarray(slope)-fine) <= 1e-2*peak)
    np.testing.assert_allclose(np.asarray(value), concrete, rtol=1e-5)
