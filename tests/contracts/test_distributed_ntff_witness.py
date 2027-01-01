"""Join selected NTFF traces before judging a far-field continuation."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

from rfx import Box, DebyePole, NTFFWitness, Simulation, SinSquaredPulse
from rfx.errors import RfxRefusal
from rfx.materials.lorentz import LorentzPole
from rfx.measurement.farfield import FarFieldResult, compute_far_field, make_ntff_box
from rfx.measurement.ntff_witness import ProjectionPlan, judge_far_field
from rfx.runners._distributed_ntff import SlabNTFF
from rfx.runners._slab_projection import FaceExchange
from rfx.runners.ntff_identification import identification_settings
from rfx.stepping.rank import mesh_ranks, rank_shard_map
from tests._multi_device_scene import host_devices


def _scene(graded, *, witnessed=True, waveform=SinSquaredPulse(3e9, 7e-11)):
    profile = dict(dz_profile=np.array([.0025]*4 + [.0035]*4 + [.003]*2)) if graded else {}
    sim = Simulation(domain=(.03,)*3, freq_max=10e9, dx=.003,
                     boundary="cpml", cpml_layers=3, **profile)
    sim.add_source((.015,)*3, "ez", waveform=waveform,
                   amplitude_kind="current")
    spec = NTFFWitness((2, 0), ((.7, .2), (1.3, 2.1))) if witnessed else None
    sim.add_ntff_box((.006,)*3, (.024,)*3, [3e9, 4e9, 5e9], witness=spec)
    return sim


def _rows(result, theta=(.7, 1.3)):
    return compute_far_field(result.ntff_data, result.ntff_box, result.grid,
                             np.asarray(theta), np.array([.2, 2.1])).witness["bins"]


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("count", [2, 3])
def test_joined_record_and_echo(graded, count):
    devices = host_devices(count)
    sim = _scene(graded)
    options = dict(n_steps=65, compute_s_params=False, skip_preflight=True)
    ref = sim.run(**options)
    joined = sim.run(devices=devices, **options)
    expected = np.asarray(ref.ntff_data.witness_channels)
    assert expected.shape == (65, 2, 2, 2) and np.max(abs(expected)) > 0
    np.testing.assert_allclose(joined.ntff_data.witness_channels, expected, rtol=0,
                               atol=9*np.spacing(np.float32(np.max(abs(expected)))))
    for a, b in zip(joined.ntff_data[:6], ref.ntff_data[:6]):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4*np.max(abs(np.asarray(b))))
    actual = _rows(joined)
    assert [r["bin_index"] for r in actual] == [2, 0]
    for row, baseline in zip(actual, _rows(ref), strict=True):
        assert row["identification"]["echo_bound_refused"]
        assert row["identification"]["reasons"] == baseline["identification"]["reasons"]
        for value, target in zip(row["E"], baseline["E"], strict=True):
            assert value["reason"].startswith("ntff:witness-echo")
            for key in ("direction", "status", "reason", "n_clamped"):
                assert value[key] == target[key]
            np.testing.assert_allclose(value["bound"], target["bound"], rtol=1e-4, atol=0)
        assert row["power"]["reason"] == row["directivity"]["reason"] == "ntff:witness-full-grid"
    assert _rows(joined, (.7,))[0]["E"][1]["reason"] == "ntff:witness-nonfinite-or-unrequested-direction"


def test_projection_storage_refused_before_stepping(monkeypatch):
    from rfx import ringdown

    devices = host_devices(2)
    monkeypatch.setattr(ringdown, "IDENTIFY_MEMORY_BOUND_BYTES", 1)
    options = dict(n_steps=7, compute_s_params=False, skip_preflight=True, devices=devices)
    with pytest.raises(RfxRefusal, match="ntff:witness-memory"):
        _scene(False).run(**options)
    result = _scene(False, witnessed=False).run(**options)
    assert result.ntff_data.witness_channels is None


@pytest.mark.parametrize("graded", [False, True])
def test_storage_limit_counts_what_several_devices_hold(graded, monkeypatch):
    from rfx import ringdown

    options = dict(n_steps=100, compute_s_params=False, skip_preflight=True)
    one = _scene(graded).run(**options).ntff_box.witness.memory
    joined = _scene(graded).run(**options, devices=host_devices(2)).ntff_box.witness.memory
    held = joined["packed_projection_bytes"] + 2*joined["padded_record_bytes"]
    assert joined["peak_bytes"] >= held + joined["judging_bytes"] + joined["fit_bytes"]
    assert joined["peak_bytes"] >= one["peak_bytes"]
    monkeypatch.setattr(ringdown, "IDENTIFY_MEMORY_BOUND_BYTES", joined["peak_bytes"])
    _scene(graded).run(**options, devices=host_devices(2))
    monkeypatch.setattr(ringdown, "IDENTIFY_MEMORY_BOUND_BYTES", joined["peak_bytes"] - 1)
    with pytest.raises(RfxRefusal, match="ntff:witness-memory"):
        _scene(graded).run(**options, devices=host_devices(2))


_POLE = 2*np.pi*8e9
_TRACED = {
    "eps": lambda v: dict(eps_r=v),
    "debye": lambda v: dict(eps_r=2., debye_poles=[DebyePole(delta_eps=v, tau=1e-11)]),
    "lorentz": lambda v: dict(eps_r=2., lorentz_poles=[
        LorentzPole(omega_0=_POLE, delta=2*np.pi*1e9, kappa=v*_POLE**2)]),
    "amplitude": lambda v: SinSquaredPulse(3e9, 7e-11, amplitude=v),
    "closure": lambda v: lambda t: v*SinSquaredPulse(3e9, 7e-11)(t),
    "none": lambda v: dict(eps_r=2.),
}


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("kind,transform", [
    *((kind, transform) for kind in _TRACED if kind != "none" for transform in ("grad", "vmap")),
    ("eps", "jit"), ("none", "jit")])
def test_traced_run_on_several_devices_is_refused(graded, kind, transform):
    def power(value):
        traced = _TRACED[kind](value)
        sim = _scene(graded, **({} if isinstance(traced, dict) else {"waveform": traced}))
        if isinstance(traced, dict):
            sim.add_material("block", **traced)
            sim.add(Box((.012,)*3, (.018,)*3), material="block")
        result = sim.run(n_steps=8, compute_s_params=False, skip_preflight=True, devices=host_devices(2))
        return jnp.sum(jnp.abs(result.ntff_data.x_lo)**2)

    call = {"jit": lambda: jax.jit(power)(1.5), "grad": lambda: jax.grad(power)(1.5),
            "vmap": lambda: jax.vmap(power)(jnp.array([1.5, 2.]))}[transform]
    with pytest.raises(RfxRefusal, match="ntff:witness-lane"):
        call()


@pytest.mark.parametrize("count", [2, 3])
def test_controlled_projection_tail_and_refusals(count):
    mesh = Mesh(np.array(host_devices(count)), ("x",))
    with jax.enable_x64():
        sim = _scene(False)
        grid = sim._build_grid()
        width = (grid.shape[0] + count - 1) // count
        box = make_ntff_box(grid, (.006,)*3, ((width-grid.pad_x_lo)*grid.dx, .024, .024), [3e9])
        assert box.i_hi == width
        exchange = FaceExchange(SlabNTFF(box, grid.shape, width, mesh, jnp.float64).parts)
        theta = np.array([np.pi/4, 3*np.pi/4])
        spec = NTFFWitness((0,), tuple((t, 0.) for t in theta))
        gains = np.array([[1., .7j], [.5, .3j]])
        weights = []
        for cells in exchange.totals:
            w = np.zeros((1, 2, cells, 4, 2), complex)
            w[0, :, :, 0, :] = gains[:, None] / (6*cells)
            w[0, :, :, 1, :] = 1j*w[0, :, :, 0, :]
            weights.append(w)
        packed = exchange.place_weights(weights, mesh)

        def project(w, sample, *, rank):
            def send(owner):
                return lambda x: exchange.send(
                    [jnp.broadcast_to(x, (size, 4)) for size in exchange.counts[owner]], owner)
            outgoing = jax.lax.switch(rank, [send(i) for i in range(count)], sample)
            return exchange.project(outgoing, w[0], rank)

        mapped = rank_shard_map(project, mesh=mesh, in_specs=(P("x"), P()), out_specs=P())
        join = jax.jit(jax.vmap(mapped, in_axes=(None, None, 0)))
        n, dt, frequency = 256, .01, 3.
        for rate, delay, reason in [(-3., .01, ""), (-3., 10., "ntff:witness-echo"),
                                    (.5, .01, "growth required by fit")]:
            pole = np.exp((rate + 2j*np.pi*frequency)*dt)
            y = pole**np.arange(n)
            samples = np.stack([y.real, y.imag, np.zeros(n), np.zeros(n)], axis=-1)
            channels = np.asarray(join(mesh_ranks(mesh), packed, samples))
            np.testing.assert_allclose(channels[:, 0], y[:, None, None]*gains, rtol=1e-12)
            z = np.exp(rate*dt)
            spectrum = dt*(1-z**n)/(1-z)*gains
            ff = FarFieldResult(spectrum[None, :, 0, None], spectrum[None, :, 1, None],
                                theta, np.array([0.]), np.array([frequency]))
            plan = ProjectionPlan(spec, dt, n, 10., 0, dict(tau_max=delay, reason=""), (),
                                  **identification_settings())

            def judge(record):
                return judge_far_field(ff, SimpleNamespace(witness_channels=record), plan)["bins"][0]

            row = judge(channels)
            reference = judge(y[:, None, None, None]*gains)
            for key in ("power", "directivity"):
                assert row[key]["status"] == ("cannot judge" if reason else "witnessed")
                assert reason in row[key]["reason"]
            if not reason:
                np.testing.assert_allclose(row["power"]["bound"], reference["power"]["bound"], rtol=1e-4)
                np.testing.assert_allclose(row["directivity"]["interval_dbi"],
                                           reference["directivity"]["interval_dbi"], rtol=1e-4)
            for value, ref in zip(row["E"], reference["E"], strict=True):
                assert value["status"] == ref["status"] == ("cannot judge" if reason else "witnessed")
                assert reason in value["reason"]
                if not reason:
                    np.testing.assert_allclose(value["bound"], ref["bound"], rtol=1e-4)
