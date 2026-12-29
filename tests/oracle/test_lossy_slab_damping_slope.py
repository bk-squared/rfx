"""The damping slope of a lossy slab in a cavity, against its closed form.

A PEC cavity (240 um square) holds a slab of eps_r 11.6964 and 2.42 S/m on its floor. The slab face cuts a cell
at 0.75, and full-tensor smoothing resolves it. Loss comes from the slab alone, so 1/Q and its slope against the
conductivity follow from the slab's transverse resonance. Refining 13, 17, 25 cells per 60 um took the error of the
reverse-mode slope from -1.1e-4 to -2.5e-5 (TM) and from 1.6e-4 to 4.4e-5 (TE).
"""

import cmath
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import newton

from rfx import Box, ModulatedGaussian, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.yee import EPS_0
from rfx.ringdown import RingdownSpec

SIDE, FACE = 240e-6, 105e-6
EPS_R, SIGMA = 11.6964, 2.42
CELLS = 13
C0 = 299792458.


def _closed_form(family, guess):
    """Frequency and d(1/Q)/d(sigma) of the lowest mode of ``family`` without variation along y."""
    def mode(sigma):
        def resonance(omega):
            eps = EPS_R - 1j*sigma/(omega*EPS_0)
            slab, air = (cmath.sqrt(e*(omega/C0)**2 - (math.pi/SIDE)**2) for e in (eps, 1.))
            below, above = cmath.tan(slab*FACE), cmath.tan(air*(SIDE-FACE))
            return slab/eps*below + air*above if family == "TM" else slab/below + air/above
        return newton(resonance, 2*math.pi*guess, rtol=1e-14)

    def inverse_q(sigma):
        return 2*mode(sigma).imag/mode(sigma).real

    h = 1e-3*SIGMA
    return mode(SIGMA).real/(2*math.pi), (inverse_q(SIGMA+h)-inverse_q(SIGMA-h))/(2*h)


def _cavity(family, sigma):
    dx = 60e-6/CELLS
    depth = 4*dx
    wall = Boundary(lo="pec", hi="pec")
    side = Boundary(lo="pmc", hi="pmc") if family == "TM" else wall
    sim = Simulation(freq_max=1e12, domain=(SIDE, depth, SIDE), dx=dx, precision="float64",
                     boundary=BoundarySpec(x=wall, y=side, z=wall))
    sim.add_material("slab", eps_r=EPS_R, sigma=sigma)
    sim.add(Box((0., -depth, 0.), (SIDE, 2*depth, FACE)) if family == "TM" else Box((0., 0., 0.), (SIDE, depth, FACE)),
            material="slab")
    sim.freeze_mesh()
    pulse = ModulatedGaussian(f0=480e9, bandwidth=.8)
    sim.add_source((SIDE/2, depth/2, 174e-6), "ez" if family == "TM" else "ey", waveform=pulse, amplitude_kind="current")
    return sim, pulse


@pytest.mark.slow
@pytest.mark.parametrize("family, guess, tau", [("TM", 266.63e9, 9.33e-11), ("TE", 335.26e9, 8.85e-11)])
def test_damping_slope_of_a_lossy_slab(family, guess, tau):
    """d(1/Q)/d(sigma) by forward mode through the solve and the pole identification."""
    target, exact = _closed_form(family, guess)
    component = "ez" if family == "TM" else "ey"
    with jax.enable_x64():
        sim, pulse = _cavity(family, SIGMA)
        geometry = sim.realized_geometry()
        z = np.asarray(geometry.nodes[2])
        k = int(np.searchsorted(z, FACE))-1
        assert geometry.domain[2].n_cells == 4*CELLS and (FACE-z[k])/(z[k+1]-z[k]) == pytest.approx(.75)
        spec = RingdownSpec(
            identification_probes=tuple(((SIDE/2, 2*60e-6/CELLS, z), component) for z in (198e-6, 54e-6, 138e-6)),
            probe_freqs=(target,), freq_max=target, sv_rel=1e-9, window_start=.5, split=.96)
        steps = math.ceil((2*pulse.t0 + 6.7*tau)/float(geometry.dt))

        def damping(sigma):
            result = _cavity(family, sigma)[0].forward(
                n_steps=steps, checkpoint=False, subpixel_smoothing="full_tensor", ringdown=spec, skip_preflight=True).ringdown
            frequency, inverse_q = result.pole(target)
            return inverse_q, frequency

        (inverse_q, frequency), (slope, _) = jax.jvp(damping, (jnp.float64(SIGMA),), (jnp.float64(1.),))
    print(family, "f", float(frequency)/target-1, "slope", float(slope)/exact-1)
    assert float(frequency) == pytest.approx(target, rel=5e-4)
    assert float(slope) == pytest.approx(exact, rel=5e-4)
