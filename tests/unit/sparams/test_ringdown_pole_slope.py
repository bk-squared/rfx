"""Slope of a fitted pole read from the derivative's own record (``rfx.ringdown.pole_slope``).

A closed cavity of 16 by 8 cells, filled with a uniform lossy dielectric. The permittivity of a slab off
the centre is the parameter p. The fields of the lowest mode give the slab the share w of its electric energy.
With the permittivity as (1 + p) in the slab and a uniform conductivity, d(1/Q)/dp / (1/Q) = -w/2 and, up to the
Yee time step, df/dp / f = -w/2. The mode with its node at the source is missing from the record, and the
slab brings it into the derivative's record.

In a nearly square cavity the missing mode lies far closer to the target than the record resolves.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.ringdown import RingdownSpec, _pencil, pole_slope
from rfx.ringdown._pole_slope import refit

DX, TARGET = .0015, 9.95e9


def _cavity(steps, *, slab=slice(11, 13), port=False):
    """``(result, tangent, slope of 1/Q through result.ringdown.pole)`` of the cavity for the slab's p."""
    drive = rfx.ModulatedGaussian(f0=10e9, bandwidth=.36, amplitude=1. if port else 1e-9, cutoff=5.5)
    sim = rfx.Simulation(domain=(.024, .012, 2*DX if port else DX), dx=DX, freq_max=16e9, boundary="pec")
    if port:
        sim.add_port((.012, .006, 0.), "ez", impedance=2000., extent=2*DX, waveform=drive)
        options = dict(port_s11_freqs=jnp.array([TARGET]), ringdown=RingdownSpec())
    else:
        sim.add_source((.012, .006, 0.), "ez", waveform=drive, amplitude_kind="current")
        options = dict(ringdown=RingdownSpec(identification_probes=(((.018, .003, 0.), "ez"),), probe_freqs=(TARGET,),
                                             freq_max=100e9))
        sim.add_probe((.018, .003, 0.), "ez")
    region = np.zeros(sim._build_grid().shape)
    region[slab] = 1.

    def solve(p):
        out = sim.forward(n_steps=steps, eps_override=jnp.asarray(1.96*(1 + p*region), jnp.float32),
                          sigma_override=jnp.full(region.shape, .001, jnp.float32), checkpoint=False,
                          skip_preflight=True, **options)
        return out, out.ringdown.pole(TARGET)[1]

    (result, _), (tangent, slope) = jax.jvp(solve, (0.,), (1.,))
    return result, tangent, float(slope)


@pytest.mark.parametrize("steps", [1492, 2128])
def test_a_mode_missing_from_the_record_does_not_move_the_slope(steps):
    """w = 1/8: half of nodes 11 and 13 and all of node 12, each weighted with sin(pi i/16)**2 over the sum 8."""
    result, tangent, slope = _cavity(steps)
    found = pole_slope(result, tangent, TARGET)
    assert abs(slope/found.inv_q + 1/16) > .5
    assert found.witness.ok, found.witness.note
    assert len(found.added_poles) and found.residual_retained > 100*found.residual
    np.testing.assert_allclose([found.d_inv_q/found.inv_q, found.df/found.f], -1/16, rtol=.01)


def test_a_change_that_brings_no_new_mode_keeps_the_slope():
    """The whole filling changes: w = 1, and the record holds every mode of its derivative."""
    result, tangent, slope = _cavity(1492, slab=slice(None))
    found = pole_slope(result, tangent, TARGET)
    assert found.witness.ok, found.witness.note
    np.testing.assert_allclose([found.d_inv_q/found.inv_q, found.df/found.f, slope/found.inv_q], -.5, rtol=.01)


def _square(corners):
    """Slope in a cavity of 16 by 16 cells, its middle 0.01 % denser: two modes 186 kHz apart, one without the source."""
    drive = rfx.ModulatedGaussian(f0=10e9, bandwidth=.36, amplitude=1e-9, cutoff=5.5)
    sim = rfx.Simulation(domain=(.024, .024, DX), dx=DX, freq_max=16e9, boundary="pec")
    sim.add_source((.012, .006, 0.), "ez", waveform=drive, amplitude_kind="current")
    sim.add_probe((.006, .006, 0.), "ez")
    spec = RingdownSpec(identification_probes=(((.006, .006, 0.), "ez"),), probe_freqs=(9.94e9,), freq_max=32e9)
    middle = np.zeros(sim._build_grid().shape)
    middle[6:10] = 1e-4
    slab = np.zeros(middle.shape)
    for start, share in corners:
        slab[start:start + 4, 2:6] = share

    def solve(p):
        return sim.forward(n_steps=1600, eps_override=jnp.asarray(1.96*(1 + middle + p*slab), jnp.float32),
                           sigma_override=jnp.asarray(.02*(1 + 6*p*slab), jnp.float32), checkpoint=False,
                           skip_preflight=True, ringdown=spec)

    return pole_slope(*jax.jvp(solve, (0.,), (1.,)), 9.94e9)


def test_a_missing_mode_too_close_to_be_fitted_fails_the_witness():
    """A corner couples the two modes: df is twice the one of the mirrored corners, and the windows agree on it."""
    wrong, right = _square([(2, 1.)]), _square([(2, .5), (10, .5)])
    assert right.witness.ok and right.bend == 0., right.witness.note
    assert wrong.df/right.df > 1.5
    assert wrong.witness.judged and not wrong.witness.ok
    assert wrong.witness.value <= wrong.witness.bar and wrong.residual <= 1e-4 and wrong.bend > .9


@pytest.mark.parametrize("cells", [10, 4])
def test_another_resonance_does_not_hide_a_missing_mode(cells):
    """Two resonances of Q 1000, each strong in one channel, and 0.1 cells above both a mode only the derivative holds.

    The poles are identified in the record, so its noise displaces them. A displaced pole bends the rest too. A probe
    that hardly sees the resonance does not raise the limit for the one that does.
    """
    line = np.pi*np.array([.1, .1 + cells/200])*(2j - 1e-3)
    step = -.1j*np.pi*np.array([.1, .1 + cells/200])
    m = np.arange(200, 400)[:, None]
    waves = np.exp(m*line)
    near = np.exp(m*(line + 2j*np.pi*.1/200))*np.exp(-.125j*np.pi)

    def fit(missing, noise=0., share=((1., .05), (.05, 1.))):
        y = (waves @ share).real + noise*np.random.default_rng(71).normal(size=(200, 2))
        dy = ((waves*m*step - 1j*near*missing) @ share).real
        poles = np.log(_pencil(y, 1e-6, 1e-6)[0].astype(complex))
        ds, resolved, residual, _, bend, added = refit(
            y, dy, poles, int(np.argmin(np.abs(poles - line[0]))), sv_rel=1e-6, unit_tol=1e-6)
        assert len(poles) == 4 and resolved and residual < 1e-4 and not len(added)
        return abs(ds.real)/abs(ds.imag), bend

    (wrong, bend), (right, straight) = fit([.002, .01]), fit([0., .01])
    assert wrong > 50*right
    assert bend > .5 and straight == 0.
    assert fit([0., 0.], 1e-9)[1] == fit([0., 0.], 1e-6)[1] == 0.
    assert fit([2e-4, 1e-3], 1e-6)[1] > .5
    assert fit([1.5e-4, 0.], 1e-6, ((1., .01), (.05, .2)))[1] > .5


def test_a_wire_port_record():
    result, tangent, slope = _cavity(3000, port=True)
    found = pole_slope(result, tangent, TARGET)
    assert found.witness.ok, found.witness.note
    assert found.d_inv_q == pytest.approx(slope, rel=.01)


def test_what_cannot_be_judged_and_what_is_refused():
    result, tangent, _ = _cavity(1492)
    away = pole_slope(result, tangent, 14e9)
    assert not away.witness.judged and not away.witness.ok and np.isnan(away.d_inv_q)
    assert away.witness.note.startswith("cannot judge:")
    still = jax.tree_util.tree_map(jnp.zeros_like, tangent)
    assert "zero" in pole_slope(result, still, TARGET).witness.note
    _, other, _ = _cavity(1492, slab=slice(5, 7))
    for pair, said in (((result, None), "jax.jvp"), ((tangent.ringdown, tangent), "jax.jvp"), ((result, other), "another result")):
        with pytest.raises(ValueError, match=said):
            pole_slope(*pair, TARGET)
