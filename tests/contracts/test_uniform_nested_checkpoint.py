"""Uniform reverse scans must replay the same physical record, including both tails."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Simulation, SnapshotSpec, Sphere
from tests.contracts.path_equivalence.comparison import compare
from tests.unit.sparams.test_ringdown_probe_channels import box, spec


def same_to_rounding(trace, plain, field_peak):
    """The accumulated law for two programs whose constants XLA groups differently.

    A differentiated run and a plain run round the constant factors of one
    update apart, so their difference grows with the record. It stays below
    1.2e-7 of the running sum of the largest field and 1e-4 of the record.
    """
    trace, plain = (np.asarray(a, dtype=np.float64)[:, 0] for a in (trace, plain))
    assert trace.shape == plain.shape == field_peak.shape
    difference = np.abs(trace - plain)
    assert np.all(difference <= 1.2e-7 * np.cumsum(field_peak))
    assert difference.max() <= 1e-4 * np.abs(plain).max()


def test_uniform_tensor_cpml_conductivity_gradient():
    """The last 12 samples depend on currents propagated through earlier checkpoints."""
    sim = Simulation(freq_max=10e9, domain=(.012, .010, .010), dx=.001,
                     boundary="cpml", cpml_layers=3)
    sim.add_material("bead", eps_r=3.)
    sim.add(Sphere((.0062, .0053, .0051), .0022), material="bead")
    sim.add_source((.003, .005, .005), "ez", amplitude_kind="field",
                   waveform=CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.)))
    sim.add_probe((.009, .005, .005), "ez")
    sigma = jnp.full(sim.freeze_mesh().shape, .02, dtype=jnp.float32)

    def objective(s, **options):
        result = sim.forward(n_steps=108, subpixel_smoothing="full_tensor",
                             sigma_override=s, **options)
        return jnp.sum(result.time_series[-12:] ** 2), result.time_series

    _, concrete = objective(sigma, checkpoint_every=(48, 7))
    assert concrete.shape == (108, 1)
    assert np.any(np.asarray(concrete[-12:]) != 0.)
    _, segmented = objective(sigma, checkpoint_segments=9)
    compare(concrete, segmented, record="concrete Ez", kind="step", measurements=[])
    frames = sim.forward(n_steps=108, subpixel_smoothing="full_tensor", sigma_override=sigma,
                         snapshot=SnapshotSpec(interval=1, components=("ex", "ey", "ez"))).snapshots
    field_peak = np.max([np.abs(np.asarray(frames[name], dtype=np.float64)).max(axis=(1, 2, 3))
                         for name in ("ex", "ey", "ez")], axis=0)
    reverse = jax.value_and_grad(objective, has_aux=True)
    (energy, history), gradient = reverse(sigma, checkpoint_segments=9)
    same_to_rounding(history, concrete, field_peak)
    assert gradient.shape == sigma.shape and np.max(np.abs(gradient)) > 0.
    for chunk, checkpoint in ((7, True), ((48, 7), False)):
        (value, trace), grad = reverse(sigma, checkpoint_every=chunk, checkpoint=checkpoint)
        same_to_rounding(trace, concrete, field_peak)
        compare(energy, value, record=f"energy {chunk}", kind="accumulated", measurements=[])
        compare(gradient, grad, record=f"d/dsigma {chunk}", kind="accumulated", measurements=[])


def test_uniform_ringdown_probe_pullback():
    """Both staggered probe clocks feed the completed spectra of a lossy PEC cavity."""
    sim = box()
    eps = jnp.full(sim.freeze_mesh().shape, 2.2, dtype=jnp.float32)

    def solve(**options):
        def objective(e):
            result = sim.forward(n_steps=900, ringdown=spec(), eps_override=e, **options)
            spectra = result.ringdown.probe_spectra
            loss = jnp.sum(jnp.abs(spectra * jnp.array([1., 377.])) ** 2)
            return loss, spectra

        return jax.jit(jax.value_and_grad(objective, has_aux=True))(eps)

    (reference, channels), gradient = solve(checkpoint_segments=30)
    (loss, spectra), grad = solve(checkpoint_every=(48, 7))
    assert np.max(np.abs(gradient)) > 0.
    for index, component in enumerate(("Ez", "Hy")):
        assert np.max(np.abs(channels[:, index])) > 0.
        compare(channels[:, index], spectra[:, index], record=component,
                kind="accumulated", measurements=[])
    compare(reference, loss, record="ringdown loss", kind="accumulated", measurements=[])
    compare(gradient, grad, record="ringdown d/deps", kind="accumulated", measurements=[])


@pytest.mark.parametrize("length", [True, 0, -2, 3.5, (), (4, 4), (4, 8), (4, False)])
def test_uniform_rejects_invalid_lengths(length):
    with pytest.raises(ValueError, match="checkpoint_every"):
        box().forward(n_steps=24, checkpoint_every=length)


def test_uniform_refuses_snapshot_with_levels():
    with pytest.raises(NotImplementedError, match="checkpoint_every") as error:
        box().forward(n_steps=24, checkpoint_every=(8, 3), snapshot=SnapshotSpec(interval=2))
    assert "snapshot" in str(error.value)


def test_uniform_refuses_adjoint_with_levels():
    from tests.unit.autodiff.test_reciprocity_adjoint import BOX_LO, BOX_HI, fixture

    sim, eps = fixture(precision="float32")
    with pytest.raises(NotImplementedError, match="checkpoint_every") as error:
        sim.forward(n_steps=24, checkpoint_every=(8, 3), gradient="adjoint",
                    design_box=(BOX_LO, BOX_HI), design_eps_override=eps)
    assert "adjoint" in str(error.value)
