"""Issue #43: streaming NTFF multi-frequency sweep.

Batched sweep must produce identical NTFFData to the single-run
sweep (same frequencies accumulated from the same source). Side
effect: sim._ntff.freqs restored on return.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rfx import CustomWaveform, Grid, NTFFData, RfxRefusal, Simulation
from rfx.ntff_sweep import ntff_sweep


def _small_sim(freqs):
    dz = np.array([0.4e-3] * 4 + [0.5e-3] * 17, dtype=np.float64)
    sim = Simulation(
        freq_max=5e9, domain=(0.02, 0.02, float(np.sum(dz))),
        dx=0.5e-3, dz_profile=dz, boundary="cpml",
    )
    sim.add_source((0.01, 0.01, 0.004), "ez")
    sim.add_ntff_box(
        corner_lo=(0.004, 0.004, 0.002),
        corner_hi=(0.016, 0.016, 0.006),
        freqs=freqs,
    )
    return sim


def _close(a, b, atol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), atol=atol, rtol=1e-5)


def test_batched_equals_full():
    full_freqs = np.array([2.0e9, 2.4e9, 2.8e9, 3.2e9], dtype=np.float64)
    sim_ref = _small_sim(full_freqs)
    ref_res = sim_ref.run(n_steps=120, compute_s_params=False)
    ref_data = ref_res.ntff_data

    sim_batch = _small_sim(np.array([full_freqs[0]]))
    batched, freqs_out = ntff_sweep(
        sim_batch, full_freqs, batch_size=2,
        run_kwargs=dict(n_steps=120, compute_s_params=False),
    )
    np.testing.assert_array_equal(freqs_out, full_freqs)
    np.testing.assert_array_equal(freqs_out, ref_res.ntff_box.freqs)
    for face in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"):
        ref_face = np.asarray(getattr(ref_data, face))
        batch_face = np.asarray(getattr(batched, face))
        assert ref_face.shape == batch_face.shape, (
            f"{face}: shape {ref_face.shape} != {batch_face.shape}")
        assert _close(ref_face, batch_face), (
            f"{face}: batched differs from full-run "
            f"max abs diff {np.max(np.abs(ref_face-batch_face))}")


def test_sweep_refuses_a_witness_before_replacing_frequencies(monkeypatch):
    from rfx import NTFFWitness
    from rfx.errors import RfxRefusal

    sim = _small_sim([2.4e9])
    sim.add_ntff_box(*sim._ntff, witness=NTFFWitness((0,), ((0.7, 0.2),)))
    monkeypatch.setattr(sim, "run", lambda **kwargs: pytest.fail("started a sweep"))
    with pytest.raises(RfxRefusal, match="ntff_sweep.*NTFFWitness"):
        ntff_sweep(sim, [2.4e9, 3.0e9], batch_size=1)


def test_requires_ntff_box():
    sim = Simulation(freq_max=5e9, domain=(0.01, 0.01, 0.005), dx=0.5e-3,
                     cpml_layers=4)
    with pytest.raises(ValueError, match="add_ntff_box"):
        ntff_sweep(sim, [2.4e9])


def test_restores_freqs_on_success():
    original = np.array([2.4e9, 3.0e9])
    sim = _small_sim(original)
    _, hz = ntff_sweep(sim, [2.4e9 + 50, 2.0e9 + 40], batch_size=1,
                       run_kwargs=dict(n_steps=40, compute_s_params=False))
    assert hz.dtype == np.float64
    np.testing.assert_array_equal(hz, [2.4e9, 2.0e9])
    restored = sim._ntff[2]
    np.testing.assert_array_equal(restored, original)


def test_restores_freqs_on_exception():
    original = np.array([2.4e9, 3.0e9])
    sim = _small_sim(original)
    with pytest.raises(TypeError):
        ntff_sweep(sim, [2.0e9], batch_size=1,
                   run_kwargs=dict(not_a_real_kwarg=True))
    restored = sim._ntff[2]
    np.testing.assert_array_equal(restored, original)


@pytest.mark.parametrize("offset, extra", [
    (0., {}),
    (1024., {"n_steps": 4400, "skip_preflight": True}),
    (1024., {"radiated_flux_box": ((.004,) * 3, (.016,) * 3)}),
])
def test_split_decay_refused_before_first_run(monkeypatch, offset, extra):
    f = 10_579_999_744.
    sim = Simulation(freq_max=11e9, domain=(.02,) * 3, dx=.001, boundary="cpml")
    sim.add_ntff_box((.003,) * 3, (.017,) * 3, freqs=[f])
    original = sim._ntff

    def unexpected_run(**kwargs):
        pytest.fail("A split adaptive sweep started a simulation")

    monkeypatch.setattr(sim, "run", unexpected_run)
    with pytest.raises(RfxRefusal, match="until_decay.*one batch.*n_steps"):
        ntff_sweep(sim, [10e9, f, f + offset], batch_size=2,
                   run_kwargs={"until_decay": .01, **extra})
    assert sim._ntff is original


def _batch_result(hz, count):
    face = np.zeros((count, 1, 1, 4), dtype=np.complex64)
    return SimpleNamespace(ntff_box=SimpleNamespace(freqs=hz),
                           ntff_data=NTFFData(*(face for _ in NTFFData._fields)))


def test_use_each_returned_box_in_request_order(monkeypatch):
    sim = _small_sim([2.4e9])
    boxes = iter([[3e9 + 32, 2e9], [3e9 + 32]])

    def run(**kwargs):
        hz = next(boxes)
        return _batch_result(hz, len(hz))

    monkeypatch.setattr(sim, "run", run)
    _, actual = ntff_sweep(sim, [3e9 + 32, 2e9 + 40, 3e9 + 32], batch_size=2)
    np.testing.assert_array_equal(actual, [3e9 + 32, 2e9, 3e9 + 32])


@pytest.mark.parametrize("batch_size", [None, 0, -1, 3, 4])
def test_single_batch_forwards_decay(monkeypatch, batch_size):
    sim = _small_sim([2.4e9])
    freqs = [2.8e9, 2e9, 2.8e9]
    calls = []

    def run(**kwargs):
        calls.append((list(sim._ntff[2]), kwargs["until_decay"]))
        return _batch_result(sim._ntff[2], len(sim._ntff[2]))

    monkeypatch.setattr(sim, "run", run)
    ntff_sweep(sim, freqs, batch_size=batch_size, run_kwargs={"until_decay": .01})
    assert calls == [(freqs, .01)]


def test_split_forced_cap_keeps_repeated_bin():
    sim = _small_sim([2.4e9])
    freqs = [2.8e9, 2e9, 2e9]
    data, bins = ntff_sweep(sim, freqs, batch_size=2,
                            run_kwargs={"until_decay": 0., "decay_max_steps": 120})
    np.testing.assert_array_equal(bins, freqs)
    first, second = np.asarray(data.x_lo)[1:]
    peak = np.max(np.abs(first))
    assert peak > 0
    assert np.max(np.abs(first - second)) <= 1e-4 * peak


@pytest.mark.parametrize("batch_size", [None, 2])
def test_distinct_requests_cannot_share_one_integrated_bin(batch_size):
    sim = Simulation(freq_max=8e9, domain=(.018,) * 3, dx=.002, cpml_layers=4)
    sim.add_source((.008,) * 3, "ez", amplitude_kind="current")
    sim.add_ntff_box((.004,) * 3, (.014,) * 3, freqs=[6e9])
    original = sim._ntff
    freqs = 7e9 + np.array([-200., 1024., 200.])
    with pytest.raises(RfxRefusal, match="6999999800.*7000000200.*7000000000"):
        ntff_sweep(sim, freqs, batch_size=batch_size, run_kwargs={"n_steps": 8})
    assert sim._ntff is original


@pytest.mark.parametrize("hz, count", [(None, 2), ([2e9], 2), ([2e9, np.nan], 2), ([2e9, 3e9], 1)])
def test_refuse_unlabelled_rows(monkeypatch, hz, count):
    sim = _small_sim([2.4e9])
    original = sim._ntff
    monkeypatch.setattr(sim, "run", lambda **kwargs: _batch_result(hz, count))
    with pytest.raises(RfxRefusal, match="frequenc"):
        ntff_sweep(sim, [2e9, 3e9])
    assert sim._ntff is original


@pytest.mark.slow
def test_delay_uses_integrated_spacing_even_with_float64_fields():
    import jax
    import jax.numpy as jnp

    geometry = dict(domain=(.060, .054, .060), freq_max=9.1e9, dx=.002, cpml_layers=9)
    requested = np.array([9e9, 9e9 + 480.])

    def sweep(shift, dt):
        def pulse(t):
            u = (jnp.rint(t / dt) - shift - 108) / 12.
            return jnp.where(jnp.abs(u) < 8, 1e-8 * u * jnp.exp(-.5 * u * u), 0.)

        sim = Simulation(**geometry, boundary="cpml", precision="float64")
        sim.add_source((.030, .024, .030), "ex", waveform=CustomWaveform(pulse),
                       amplitude_kind="current")
        sim.add_probe((.030, .024, .048), "ex")
        sim.add_ntff_box((.006,) * 3, (.054, .048, .054), freqs=requested)
        data, hz = ntff_sweep(sim, requested, run_kwargs={"n_steps": 1080 + shift})
        np.testing.assert_array_equal(hz, [8_999_999_488., 9_000_000_512.])
        return np.asarray(data.z_hi)[:, 12, 9, 3], hz

    with jax.enable_x64():
        dt = Grid(**geometry).dt
        original, hz = sweep(0, dt)
        delayed, _ = sweep(135, dt)
    assert np.all(np.abs(original) > 0)
    ratio = delayed / original
    expected = 135 * dt
    np.testing.assert_allclose(ratio, np.exp(-2j * np.pi * hz * expected), rtol=0, atol=1e-10)
    delay = -np.angle(ratio[1] / ratio[0]) / (2 * np.pi * (hz[1] - hz[0]))
    assert delay == pytest.approx(expected, rel=1e-6, abs=0)
