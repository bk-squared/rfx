"""Flux through a plane beside a pinned plate, differentiated in the stretch of the mesh."""
import jax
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
    return np.array([np.asarray(flux_spectrum(out.flux_monitors[axis])) for axis in "xy"])


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("case", ["a", "c"])
def test_the_reference_derivative_and_the_refusal(case, regional):
    jax.config.update("jax_enable_x64", True)
    try:
        zero = _flux(0., case, regional)
        steps = {h: (_flux(h*DX, case, regional) - _flux(-h*DX, case, regional))/(2*h*DX) for h in (.02, .01)}
        peak = abs(steps[.01]).max(axis=1, keepdims=True)
        print("\ncase", case, "region" if regional else "plane", "flux", zero.tolist())
        print("derivative over flux, per DX", (steps[.01]*DX/zero).tolist())
        print("two steps differ by", (abs(steps[.02]-steps[.01])/peak).max(axis=1).tolist())
        with pytest.raises(Exception, match="traced cell widths") as refused:
            jax.jvp(lambda d: _build(d, case, regional).forward(n_steps=1200, skip_preflight=True).flux_monitors["x"],
                    (0.,), (1.,))
        print("traced:", type(refused.value).__name__)
    finally:
        jax.config.update("jax_enable_x64", False)
