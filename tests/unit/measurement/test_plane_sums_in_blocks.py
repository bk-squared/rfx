"""A large plane with 32 or more frequencies adds its samples 16 at a time; any other adds them at every step.

The same bins asked for on one plane of 40 bins (in blocks) and on two planes of 20 (every step) must agree. The bars against
the peak hold because the source excites the bins; the general bar is against the size of the added terms.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx import resumable as rs
from rfx.measurement.accumulators import BLOCK
from tests.unit.resumable.fixtures import chain, ordinary_kwargs

BINS = np.linspace(2e9, 10e9, 40)
PARTS = (("whole", BINS), ("low", BINS[:20]), ("high", BINS[20:]))


def scene(graded=False, component="ez", material=False, axis="z", parts=PARTS, region=None):
    kw = dict(dz_profile=np.r_[np.full(8, 1e-3), np.full(8, .9e-3)]) if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .0152 if graded else .016), dx=1e-3,
                     boundary="cpml", cpml_layers=4, **kw)
    if material:
        from rfx import Box
        sim.add_material("block", eps_r=2.0)
        sim.add(Box((.006, .006, .006), (.01, .01, .01)), material="block")
    sim.add_source((.008, .008, .008), "ez", amplitude_kind="current")
    sim.add_probe((.01, .008, .008), "ez")
    for name, freqs in parts:
        sim.add_dft_plane_probe(axis=axis, coordinate=.01, component=component, freqs=freqs, name=name,
                                region=region)
    return sim


def agree(planes, bar=1e-6):
    whole, low, high = (np.asarray(getattr(planes[name], "accumulator", planes[name])) for name, _ in PARTS)
    parts = np.concatenate((low, high), axis=-3)
    assert np.abs(parts).max() > 0
    assert np.abs(whole - parts).max() <= bar * np.abs(parts).max()


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
@pytest.mark.parametrize("n_steps", (BLOCK - 6, 8 * BLOCK, 8 * BLOCK + 9))
def test_a_record_of_any_length_reads_every_sample(graded, n_steps):
    agree(scene(graded, "hx").run(n_steps=n_steps, compute_s_params=False).dft_planes)


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
def test_a_run_stopped_by_its_decay_reads_every_sample(graded):
    result = scene(graded).run(until_decay=1e-1, decay_max_steps=331, decay_check_interval=50, compute_s_params=False)
    assert len(result.time_series) % BLOCK
    agree(result.dft_planes)


def on_a_cpu(monkeypatch):
    from rfx.backend import backend_class
    from rfx.measurement import accumulators
    monkeypatch.setattr(accumulators, "backend_class", lambda: backend_class("cpu"))


def test_a_sum_is_as_exact_as_its_terms_also_where_the_source_has_no_energy(monkeypatch):
    """A 10 GHz pulse at 22 to 26 GHz: the remainder is 1e-4 of the added terms or less, and keeps fewer digits."""
    from types import SimpleNamespace
    from rfx.measurement import accumulators
    on_a_cpu(monkeypatch)
    dt, n_steps = 1.9e-12, 601
    t = np.arange(n_steps)[:, None, None] * dt - 4.5e-10 - np.arange(36).reshape(6, 6) * 3e-12
    samples = (np.exp(-(t / 1e-10) ** 2) * np.sin(2 * np.pi * 1e10 * t)).astype(np.float32)
    terms = dt * np.abs(samples).sum(0).max()

    def off(freqs, least):
        monkeypatch.setattr(accumulators, "BLOCK_MIN_SUMS", least)
        meta = ((accumulators.field_channel("ez"), 2, 0, freqs, None),)
        probe = SimpleNamespace(accumulator=jnp.zeros((40, 6, 6), jnp.complex64), compensation=None, window="rect")

        def step(acc, each):
            n, sample = each
            return tuple(accumulators.planes(SimpleNamespace(ez=sample[..., None]), acc, meta, dt, n)[0]), None
        acc, _ = jax.jit(lambda a: jax.lax.scan(step, a, (jnp.arange(n_steps), samples)))(
            accumulators.plane_carry((probe,), real_samples=True))
        assert accumulators._in_blocks(acc[0]) == (least == 1)
        got, = accumulators.plane_sums(acc, meta, dt, n_steps)
        weight = np.exp(-2j * np.pi * np.outer(freqs, (np.arange(n_steps) + 1) * dt)) * dt
        exact = np.tensordot(weight, samples.astype(np.float64), axes=1)
        return np.abs(np.asarray(got) - exact).max(), np.abs(exact).max()

    for freqs in (np.linspace(9e9, 11e9, 40), np.linspace(22e9, 26e9, 40)):
        (blocks, peak), (every_step, _) = off(freqs, 1), off(freqs, 10**9)
        assert max(blocks, every_step) <= 2e-7 * terms
    assert peak < 1e-4 * terms


@pytest.mark.parametrize("window", ("hann", "tukey"))
def test_a_plane_with_a_time_window_keeps_its_weights(monkeypatch, window):
    from types import SimpleNamespace
    from rfx.measurement import accumulators
    from rfx.measurement.dft import dft_window_weight
    from rfx.measurement.probes import init_dft_plane_probe
    on_a_cpu(monkeypatch)
    dt, n_steps = 1.9e-12, 200
    probe = init_dft_plane_probe(2, 0, "ez", jnp.asarray(BINS, jnp.float32), (6, 6, 1), dft_total_steps=n_steps,
                                 dft_window=window)
    assert probe.accumulator.size >= accumulators.BLOCK_MIN_SUMS
    samples = np.random.default_rng(0).standard_normal((n_steps, 6, 6)).astype(np.float32)
    meta = accumulators.plane_metadata((probe,))

    def step(acc, each):
        n, sample = each
        return tuple(accumulators.planes(SimpleNamespace(ez=sample[..., None]), acc, meta, dt, n)[0]), None
    acc, _ = jax.jit(lambda a: jax.lax.scan(step, a, (jnp.arange(n_steps), samples)))(
        accumulators.plane_carry((probe,), real_samples=True))
    got, = accumulators.plane_sums(acc, meta, dt, n_steps)
    steps = np.arange(n_steps)
    shape = np.array([float(dft_window_weight(n, n_steps, window, probe.window_alpha)) for n in steps])
    weight = np.exp(-2j * np.pi * np.outer(BINS, (steps + 1) * dt)) * dt * shape
    exact = np.tensordot(weight, samples.astype(np.float64), axes=1)
    assert np.abs(np.asarray(got) - exact).max() <= 1e-5 * np.abs(exact).max()


def test_the_error_of_a_sum_does_not_grow_with_the_record(monkeypatch):
    """Without its rounding correction the sum of 2**18 samples was 2e-5 of the peak off."""
    from types import SimpleNamespace
    from rfx.measurement import accumulators, dft
    on_a_cpu(monkeypatch)
    monkeypatch.setattr(accumulators, "BLOCK_MIN_SUMS", 1)
    freqs, dt, total = jnp.linspace(1e9, 4e9, 32), 2.5e-12, 2**18
    channel = "E"
    probe = SimpleNamespace(accumulator=jnp.zeros((32, 2, 2), jnp.complex64), compensation=None, window="rect")
    meta = ((channel, None, None, freqs, None),)
    (paired, kept), = accumulators.plane_carry((probe,), real_samples=True)
    turn = 2 * np.pi * float(freqs[5]) * dt

    def sample(n):
        return jnp.cos(turn * n + jnp.arange(4.).reshape(2, 2)).astype(jnp.float32)

    def add(paired, first):
        rows = jax.vmap(sample)(first + jnp.arange(BLOCK))
        return accumulators._add_kept([paired], [rows], meta, dt, first)[0], None
    paired, _ = jax.jit(lambda p: jax.lax.scan(add, p, jnp.arange(0, total, BLOCK)))(paired)
    got, = accumulators.plane_sums(((paired, kept),), meta, dt, total)
    reference = np.zeros((32, 2, 2), np.complex128)
    for start in range(0, total, 2**14):
        steps = jnp.arange(start, start + 2**14)
        weight = np.asarray(jax.vmap(lambda n: dft.phase(n, freqs, dt, channel, dtype=jnp.complex64))(steps), np.complex128)
        reference += np.tensordot(weight.T, np.asarray(jax.vmap(sample)(steps), np.float64), axes=1)
    assert np.abs(np.asarray(got) - reference).max() <= 1e-6 * np.abs(reference).max()


def test_a_vmapped_sweep_reads_every_sample():
    from rfx.vmap_sweep import vmap_material_sweep
    planes = vmap_material_sweep(scene(material=True), "block.eps_r", np.array([2., 4.]), n_steps=6 * BLOCK + 5).dft_planes
    agree(planes)
    assert np.abs(planes["whole"][0] - planes["whole"][1]).max() > 1e-3 * np.abs(planes["whole"]).max()


def test_a_gpu_adds_every_sample_at_its_step(monkeypatch):
    from types import SimpleNamespace
    from rfx.backend import backend_class
    from rfx.measurement import accumulators
    probe = SimpleNamespace(accumulator=jnp.zeros((40, 5, 6), jnp.complex64), compensation=None, window="rect")
    kinds = []
    for platform in ("cpu", "gpu"):
        monkeypatch.setattr(accumulators, "backend_class", lambda: backend_class(platform))
        (_, second), = accumulators.plane_carry((probe,), real_samples=True)
        kinds.append((second.dtype, second.shape[0]))
    assert kinds == [(jnp.float32, BLOCK), (jnp.complex64, 40)]


@pytest.mark.parametrize("shape, blocks", (((584, 1, 1), False), ((40, 5, 5), False), ((31, 57, 57), False),
                                           ((32, 4, 8), True)))
def test_a_plane_too_small_to_gain_adds_every_sample_at_its_step(monkeypatch, shape, blocks):
    from types import SimpleNamespace
    from rfx.measurement import accumulators
    on_a_cpu(monkeypatch)
    probe = SimpleNamespace(accumulator=jnp.zeros(shape, jnp.complex64), compensation=None, window="rect")
    acc, = accumulators.plane_carry((probe,), real_samples=True)
    assert accumulators._in_blocks(acc) == blocks


@pytest.mark.parametrize("entry", ("run", "forward"))
def test_an_interrupted_run_keeps_the_samples_of_an_open_block(entry):
    total = 8 * BLOCK + 9
    options = ordinary_kwargs(entry)
    prepared = rs.prepare(scene(axis="x"), total_steps=total, entry=entry, **options)
    _, _, final = chain(prepared, (30, 61, total - 91))
    agree(final.result.dft_planes)


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
@pytest.mark.parametrize("options", ({}, {"checkpoint_every": 16}, {"checkpoint": False}),
                         ids=("remat", "segments", "stored"))
def test_the_gradient_is_that_of_the_sum_at_every_step(graded, options):
    sim, n_steps = scene(graded), 6 * BLOCK + 5
    shape = sim._build_realized_grid().shape

    def energy(eps, names):
        planes = sim.forward(eps_override=eps, n_steps=n_steps, skip_preflight=True, **options).dft_planes
        return sum(jnp.sum(jnp.abs(planes[n].accumulator) ** 2) for n in names) * 1e24

    ones = jnp.ones(shape, jnp.float32)
    whole, parts = (np.asarray(jax.jit(jax.grad(energy), static_argnums=1)(ones, names))
                    for names in (("whole",), ("low", "high")))
    assert np.abs(parts).max() > 0
    assert np.abs(whole - parts).max() <= 1e-5 * np.abs(parts).max()


@pytest.mark.parametrize("component", ("ez", "hy"))
def test_the_adjoint_gradient_reads_the_plain_sums(monkeypatch, component):
    from rfx.measurement import accumulators
    sim = scene(component=component, parts=(("whole", np.linspace(2e9, 80e9, 40)),), region=(8, 14, 8, 14))
    box = (.004, .004, .004), (.006, .006, .006)

    def gradient(kind):
        def energy(eps):
            planes = sim.forward(design_box=box, design_eps_override=eps, n_steps=1605, gradient=kind,
                                 skip_preflight=True).dft_planes
            return jnp.sum(jnp.abs(planes["whole"].accumulator) ** 2) * 1e24
        return np.asarray(jax.jit(jax.grad(energy))(jnp.full((3, 3, 3), 2., jnp.float32)))

    blocks, stored = gradient("adjoint"), gradient("autodiff")
    monkeypatch.setattr(accumulators, "BLOCK_MIN_BINS", 41)
    every_step = gradient("adjoint")
    peak = np.abs(every_step).max()
    assert peak > 0
    assert np.abs(blocks - every_step).max() <= 1e-5 * peak
    assert np.abs(blocks - stored).max() <= 1e-2 * peak


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="the blocks and this bar are for a CPU")
@pytest.mark.parametrize("nf, planes", ((31, 1), (40, 1), (40, 3)), ids=("every step", "blocks", "three planes"))
def test_the_memory_of_a_stored_gradient_grows_as_estimated(nf, planes):
    sim = scene(parts=tuple((f"p{i}", np.linspace(2e9, 10e9, nf)) for i in range(planes)))
    box = (.002, .002, .002), (.004, .004, .004)
    sizes = []
    for n_steps in (256, 384):
        def energy(eps, sigma):
            read = sim.forward(design_box=box, design_eps_override=eps, design_sigma_override=sigma, n_steps=n_steps,
                               checkpoint=False, skip_preflight=True).dft_planes
            return sum(jnp.sum(jnp.abs(plane.accumulator) ** 2) for plane in read.values()) * 1e24
        ones = jnp.ones((3, 3, 3), jnp.float32)
        compiled = jax.jit(jax.grad(energy, argnums=(0, 1))).lower(ones, ones * 0).compile()
        estimate = sim.estimate_ad_memory(n_steps, design_box=box, checkpoint=False)
        sizes.append((compiled.memory_analysis().temp_size_in_bytes, estimate.ad_full_gb * 1e9))
    grown, estimated = np.diff(sizes, axis=0)[0] / 128
    assert abs(grown - estimated) <= 1


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
def test_the_memory_estimate_knows_the_kept_samples(graded):
    from rfx.api._ad_carry import read_carry
    sim = scene(graded)
    grid = sim._build_realized_grid()
    saved, excluded, warnings = read_carry(
        sim, grid, 128, design_box=None, design="permittivity", shape=grid.shape, checkpoint=True,
        checkpoint_every=None, checkpoint_segments=None, n_warmup=0)
    assert not warnings
    assert len([x for x in excluded if x["name"].startswith("dft_planes")]) == 6
    assert not [x for x in saved if x["shape"][:1] == [BLOCK]]
