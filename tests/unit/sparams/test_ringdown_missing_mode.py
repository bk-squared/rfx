"""A mode that the record does not hold and its derivative does: the gradient witness has to see it.

On a symmetric structure a mode with its node at the probe, or at the source, leaves nothing in the
record. A parameter that breaks the symmetry gives the mode a first-order part, which the poles
found in the record cannot carry past the end of the record.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.ringdown import RingdownSpec, gradient_witness
from tests._x64_compat import enable_x64


def judge(sim, objective, spec, steps, **options):
    def both(p):
        out = sim.forward(n_steps=steps, checkpoint=False, skip_preflight=True, ringdown=spec, **options["at"](p)).ringdown
        first = out.probe_spectra if spec.probe_freqs is not None else out.s_params
        second = out.probe_spectra_long if spec.probe_freqs is not None else out.s_params_long
        return (objective(first), objective(second)), out

    _, pull, out = jax.vjp(both, 0., has_aux=True)
    (gradient,), (other,) = pull((1., 0.)), pull((0., 1.))
    return float(gradient), gradient_witness(gradient, other, ringdown=out)


@pytest.mark.parametrize("probes", [1, 2])
def test_probe_on_the_node_of_a_mode(probes):
    """A slab moves a node onto or off the probe. Reference -56.07996: a Helmholtz solve of the same cells at the Yee step."""
    with enable_x64():
        sim = rfx.Simulation(domain=(.016, .010, .002), dx=.001, freq_max=30e9, boundary="pec", precision="float64")
        for z in (0., .001):
            sim.add_source((.004, .005, z), "ez", amplitude_kind="current",
                           waveform=rfx.ModulatedGaussian(f0=15e9, bandwidth=.35, amplitude=1e-9))
        slab = jnp.zeros((17, 11, 3)).at[2:6].set(1.)
        spec = RingdownSpec(identification_probes=(((.008, .005, .001), "ez"), ((.012, .005, .001), "ez"))[:probes],
                            probe_freqs=(15948657404., 16012388302.))
        gradient, witness = judge(sim, lambda x: 2 * jnp.log(jnp.abs(x[0, 0] / x[1, 0])), spec, 1500, at=lambda p: dict(
            eps_override=2.25 + p * slab, sigma_override=jnp.full(slab.shape, .004)))
        assert witness.judged
        if probes == 1:
            assert not witness.ok and witness.value > .1 and gradient > 0
        else:
            assert witness.ok and gradient == pytest.approx(-56.07996, rel=1e-4)


def test_source_on_the_node_of_a_mode():
    """No probe shows a mode that is not driven, so more probes do not make the gradient right; the witness fails."""
    with enable_x64():
        dx = .00125
        sim = rfx.Simulation(domain=(.015, .010, dx), dx=dx, boundary="pec", freq_max=24e9, precision="float64")
        sim.add_source((.0075, .005, 0.), "ez", amplitude_kind="current",
                       waveform=rfx.GaussianPulse(f0=13e9, bandwidth=.7, amplitude=1e-9, cutoff=5.))
        half = jnp.asarray(np.broadcast_to(np.sign(5.5 - np.arange(13))[:, None, None], (13, 9, 2)))
        spec = RingdownSpec(identification_probes=tuple(((i * dx, j * dx, 0.), "ez") for i, j in ((3, 4), (9, 4))),
                            probe_freqs=(14.2412e9, 14.3128e9))
        _, witness = judge(sim, lambda x: 2 * jnp.log(jnp.abs(x[1, 0] / x[1, 1])), spec, 1500, at=lambda p: dict(
            eps_override=jnp.full(half.shape, 3.), sigma_override=.008 + p * half))
        assert witness.judged and not witness.ok and witness.value > .05
