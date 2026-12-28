"""#2217: only conductive E components retain E_prev on the box tape."""

from collections import Counter
import re

import jax
from jax.ad_checkpoint import print_saved_residuals
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx._runtime_floor import _version_key
from rfx.core.yee import MaterialArrays
import rfx.model.materials as material_model


BOX = ((.010, .008, .006), (.014, .012, .010))
STEPS = 80


def _scene(kind):
    sim = Simulation(freq_max=16e9, domain=(.024, .020, .016), dx=.002,
                     boundary="cpml", cpml_layers=5)
    sim.add_source((.004, .010, .008), "ez", amplitude_kind="field",
                   waveform=GaussianPulse(f0=8e9, bandwidth=.8))
    sim.add_probe((.020, .010, .008), "ez")
    if kind == "lossy":
        sim.add_material("lossy", eps_r=1., sigma=.01)
        sim.add(Box((0., 0., 0.), (.024, .020, .016)), material="lossy")
    if kind.startswith("held"):
        sim.add_port((.012, .010, .008), "ez", impedance=50., excite=False)
    return sim


def _loss(sim, kind, *, checkpoint=False):
    """Conductivity entries remain concrete when only permittivity is differentiated."""
    edge_zeros = tuple(jnp.zeros((3, 3, 3), jnp.float32) for _ in range(3))

    def loss(eps):
        options = {}
        if kind == "designed-sigma":
            options["design_sigma_override"] = eps * .005
        elif kind == "held-edge-tuple":
            options["design_sigma_override"] = edge_zeros
        result = sim.forward(
            design_box=BOX, design_eps_override=eps,
            design_box_holds_ports=kind.startswith("held"),
            n_steps=STEPS, checkpoint=checkpoint, skip_preflight=True,
            **options)
        return jnp.sum(result.time_series ** 2)

    return loss


@pytest.mark.parametrize("kind,arrays", [
    ("lossless", 3), ("lossy", 6), ("designed-sigma", 6),
    ("held", 4), ("held-edge-tuple", 4),
])
def test_saved_window_residuals(kind, arrays, capsys):
    """The saved tape counts the four written nodes per axis for three declared cells, excluding the minus-side computation context."""
    sim = _scene(kind)
    eps = jnp.full((3, 3, 3), 2., jnp.float32)
    print_saved_residuals(jax.jit(_loss(sim, kind)), eps)
    saved = capsys.readouterr().out
    windows = re.findall(r"f32\[80,4,4,4\]", saved)
    assert len(windows) == arrays, saved


@pytest.mark.parametrize('checkpoint, kind', [
    (checkpoint, kind)
    for kind in ['lossless', 'lossy', 'held-edge-tuple']
    for checkpoint in [False, True]
    if not checkpoint
])
def test_value_and_gradient_bits_against_original_builder(kind, checkpoint, monkeypatch):
    """The all-false reference pins derivatives without stopping Ca."""
    sim = _scene(kind)
    loss = _loss(sim, kind, checkpoint=checkpoint)
    eps = jnp.linspace(1.5, 3., 27, dtype=jnp.float32).reshape((3, 3, 3))
    actual = jax.jit(jax.value_and_grad(lambda e: loss(e)))(eps)
    monkeypatch.setattr(material_model, "_design_box_constant_ca",
                        lambda *args, **kwargs: (False, False, False))
    reference = jax.jit(jax.value_and_grad(lambda e: loss(e)))(eps)
    assert np.any(np.asarray(reference[1]) != 0), "fixture gradient vanished"
    for got, expected in zip(actual, reference):
        assert np.all(np.isfinite(np.asarray(got)))
        assert np.asarray(got).tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize('nfreq, checkpoint, segments, design, step_bytes', [
    (nfreq, checkpoint, segments, design, step_bytes)
    for design,step_bytes in [('permittivity', 1536), ('occupancy', 768)]
    for checkpoint,segments in [(False, None), (False, 2), (True, 2)]
    for nfreq in [0, 2, 5]
    if not (segments == 2 and (nfreq == 5 or (nfreq == 2 and design == 'occupancy')))
])
def test_estimate_write_window(design, step_bytes, checkpoint, segments, nfreq):
    """One complex64 phase per frequency is independent of the 2x3 plane area."""
    sim = _scene("lossless")
    if nfreq:
        sim.add_dft_plane_probe(axis="x", coordinate=.020, component="ez",
                                freqs=jnp.linspace(6e9, 9e9, nfreq), name="out",
                                region=(5, 7, 5, 8))
    estimate = sim.estimate_ad_memory(
        STEPS, design_box=BOX, design=design, checkpoint=checkpoint,
        checkpoint_segments=segments)
    assert estimate.tape_window_cells == 64
    assert estimate.tape_step_bytes == step_bytes + nfreq * 8


@pytest.mark.parametrize('nfreq, feature, components', [
    (nfreq, feature, components)
    for feature,components in [('flux', 4), ('ntff', 4), ('combined', 9)]
    for nfreq in [2, 5]
    if nfreq != 5 or feature == 'combined'
])
def test_observation_residuals_match_box_estimate(feature, components, nfreq, capsys):
    sim = _scene("lossless")
    freqs = jnp.linspace(6e9, 9e9, nfreq)
    if feature in ("flux", "combined"):
        sim.add_flux_monitor(axis="x", coordinate=.020, freqs=freqs, name="flux")
    if feature in ("ntff", "combined"):
        sim.add_ntff_box((.006, .006, .006), (.018, .014, .012), freqs=freqs)
    if feature == "combined":
        sim.add_dft_plane_probe(axis="x", coordinate=.020, component="ez",
                                freqs=freqs, name="out", region=(5, 7, 5, 8))

    def loss(eps):
        result = sim.forward(design_box=BOX, design_eps_override=eps,
                             n_steps=STEPS, checkpoint=False, skip_preflight=True)
        leaves = []
        if result.ntff_data is not None:
            leaves.extend(jax.tree.leaves(result.ntff_data))
        if feature in ("flux", "combined"):
            monitor = result.flux_monitors["flux"]
            leaves.extend(getattr(monitor, name) for name in
                          ("e1_dft", "e2_dft", "h1_dft", "h2_dft"))
        if feature == "combined":
            leaves.append(result.dft_planes["out"].accumulator)
        return sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in leaves)

    print_saved_residuals(loss, jnp.full((3, 3, 3), 2., jnp.float32))
    residuals = capsys.readouterr().out
    estimate = sim.estimate_ad_memory(STEPS, design_box=BOX, checkpoint=False)
    per_face = _version_key(jax.__version__) >= _version_key("0.12.1")
    has_ntff = feature in ("ntff", "combined")
    counted = components + (5 * 4 if per_face and has_ntff else 0)
    assert estimate.tape_step_bytes == 6 * 4**3 * 4 + counted * nfreq * 8

    histories = Counter(re.findall(rf"^\w+\[{STEPS}(?:,\d+)*\]", residuals, re.MULTILINE))
    expected = Counter({f"f32[{STEPS},4,4,4]": 3})
    dtype, parts = ("f32", 2) if per_face else ("c64", 1)
    singles = components - (4 if has_ntff else 0)
    if singles:
        expected[f"{dtype}[{STEPS},{nfreq},1,1]"] = parts * singles
    if has_ntff:
        expected[f"{dtype}[{STEPS},{nfreq},1,1,4]"] = parts * (6 if per_face else 1)
    assert histories == expected, residuals


def test_unsegmented_checkpoint_bound_is_unchanged():
    """The checkpoint estimate retains the six-array computation-window bound."""
    estimate = _scene("lossless").estimate_ad_memory(
        STEPS, design_box=BOX, checkpoint=True)
    assert estimate.tape_is_bound
    assert estimate.tape_window_cells == 125
    assert estimate.tape_step_bytes == estimate.carry_bytes + 3000


@pytest.mark.parametrize("carrier", ["background", "edge", "film", "lumped"])
def test_zero_traced_conductivity_keeps_its_ca_derivative(carrier):
    """A zero primal is insufficient when conductivity itself is designed."""
    shape = (7, 7, 7)
    zero = jnp.zeros(shape, jnp.float32)
    mats = MaterialArrays(jnp.ones(shape), zero, jnp.ones(shape))
    eps = jnp.full((3, 3, 3), 2., jnp.float32)
    bounds = (2, 5, 2, 5, 2, 5)

    def ca_sum(sigma):
        background, edge = mats, None
        if carrier == "background":
            background = mats._replace(sigma=sigma)
        elif carrier == "edge":
            edge = (eps * 0., eps * 0., sigma[2:5, 2:5, 2:5])
        elif carrier == "film":
            background = mats._replace(sigma_film=(None, None, sigma))
        else:
            background = mats._replace(sigma_lumped=(None, None, sigma))
        _, ca, _ = material_model._design_box_edge_coeffs(
            bounds, eps, edge, background, 1e-12, shape)
        return jnp.sum(ca[2])

    gradient = np.asarray(jax.jit(jax.grad(ca_sum))(zero))
    assert np.all(np.isfinite(gradient))
    assert np.any(gradient != 0)
