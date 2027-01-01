"""Graded forward on several devices: values, gradients, transforms and live memory.

Fresh subprocesses isolate live-array accounting and the virtual-device count.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation
from rfx.materials.lorentz import lorentz_pole
from rfx.runners import distributed_nu as nu

pytestmark = pytest.mark.distributed
ROOT = Path(__file__).resolve().parents[3]


def _model(case="mixed", large=False):
    """CPML plus the endpoint adds five cells on each axis, so the memory gate's actual grid is (45, 29, 29)."""
    nx, ny, nz = (40, 24, 24) if large else (12, 7, 7)
    dz = np.full(nz, 1e-3)
    dz[:nz // 3] *= .8
    sim = Simulation(
        freq_max=15e9, domain=(nx * 1e-3, ny * 1e-3, float(dz.sum())),
        dx=1e-3, dz_profile=dz, boundary="cpml", cpml_layers=2,
    )
    poles = {}
    if case in ("mixed", "occupancy", "sigma", "debye"):
        poles["debye_poles"] = [DebyePole(1., 1e-11)]
    if case in ("mixed", "occupancy", "sigma", "lorentz"):
        poles["lorentz_poles"] = [lorentz_pole(1., 2 * np.pi * 3e9, 1e9)]
    sim.add_material("block", eps_r=4.4, sigma=.02, mu_r=1.5, **poles)
    pec_z = np.cumsum(np.r_[np.full(2, dz[0]), dz]) - 2 * dz[0]
    block = (Box((12 * 1e-3, 5 * 1e-3, float(pec_z[7])),
                 (28 * 1e-3, 19 * 1e-3, float(pec_z[21]))) if large else
             Box((.3 * nx * 1e-3, .2 * ny * 1e-3, .2 * dz.sum()),
                 (.7 * nx * 1e-3, .8 * ny * 1e-3, .8 * dz.sum())))
    sim.add(block, material="block")
    conductor = (Box((18 * 1e-3, 10 * 1e-3, float(pec_z[12])),
                     (22 * 1e-3, 14 * 1e-3, float(pec_z[16]))) if large else
                 Box((5 * 1e-3, 3 * 1e-3, float(pec_z[4])),
                     (7 * 1e-3, 4 * 1e-3, float(pec_z[5]))))
    sim.add(conductor, material="pec")
    sim.add_source((.45 * nx * 1e-3, .7 * ny * 1e-3, .5 * dz.sum()),
                   "ez", amplitude_kind="field")
    sim.add_probe((.6 * nx * 1e-3, .7 * ny * 1e-3, .5 * dz.sum()), "ez")
    return sim


def _inputs(sim, case):
    shape = sim._build_nonuniform_grid().shape
    rng = np.random.default_rng(1217)
    eps = jnp.asarray(rng.uniform(1.2, 4.8, shape).astype(np.float32))
    kwargs = {}
    if case == "occupancy":
        kwargs["pec_occupancy_override"] = jnp.asarray(rng.uniform(0, .2, shape).astype(np.float32))
    if case == "sigma":
        kwargs["sigma_override"] = jnp.asarray(rng.uniform(0, .04, shape).astype(np.float32))
    return eps, kwargs


def _forward(sim, eps, kwargs, devices=None):
    several = {} if devices == 1 else dict(distributed=True, devices=jax.devices("cpu"))
    return sim.forward(eps_override=eps, n_steps=8, skip_preflight=True, **several, **kwargs).time_series


def _within(a, b, label, *, poles=False, summed=False):
    """9 float32 ULP of the peak per step, 1e-4 of it for a sum over the record. A pole medium
    is not bit-stable across compiled forms: 1.2e-7 of the running sum of the peak field."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label
    peak = np.max(np.abs(b))
    assert peak > 0, label + " is zero"
    if summed:
        assert np.max(np.abs(a - b)) <= 1e-4 * peak, label
        return
    bar = 9 * float(np.spacing(np.float32(peak)))
    if poles:
        bar = np.maximum(bar, 1.2e-7 * np.cumsum(np.max(np.abs(b), axis=1)))
    assert np.all(np.max(np.abs(a - b), axis=1) <= bar), (label, float(np.max(np.abs(a - b))), peak)


def _values(case, checkpoint, warmup):
    sim = _model(case)
    eps, kwargs = _inputs(sim, case)
    kwargs.update(checkpoint_every=checkpoint, n_warmup=warmup)

    def evaluate(devices):
        f = lambda e: _forward(sim, e, kwargs, devices)
        return f(eps), jax.grad(lambda e: jnp.sum(f(e) ** 2))(eps)

    (many, many_gradient), (one, one_gradient) = evaluate(None), evaluate(1)
    _within(many, one, f"{case} record", poles=case != "lossy")
    _within(many_gradient, one_gradient, f"{case} gradient", summed=True)


def _transforms(transform):
    sim = _model()
    eps, kwargs = _inputs(sim, "mixed")
    f = lambda e: _forward(sim, e, kwargs)

    def loss(e):
        trace = f(e)
        return jnp.sum(trace ** 2), trace

    primal = {
        "jvp": lambda: jax.jvp(f, (eps,), (jnp.ones_like(eps),))[0],
        "vjp": lambda: jax.vjp(f, eps)[0],
        "value_and_grad": lambda: jax.value_and_grad(loss, has_aux=True)(eps)[0][1],
        "stop_gradient": lambda: f(jax.lax.stop_gradient(eps)),
    }[transform]()
    _within(primal, f(eps), transform, poles=True)


def _memory(mode, mutation="none"):
    """The 30% bound covers small replicated profiles and scalars, excluding the caller-owned eps buffer."""
    sim = _model(large=True)
    grid = sim._build_nonuniform_grid()
    cells = int(np.prod(grid.shape))
    eps = jnp.full(grid.shape, 1.5, dtype=jnp.float32)
    devices = jax.devices("cpu")
    records, retained = [], []
    scan = jax.lax.scan

    def traced_scan(*args, **kwargs):
        if not records:
            per_device = {str(d): 0 for d in devices}
            whole = []
            for arr in jax.live_arrays():
                for shard in arr.addressable_shards:
                    per_device[str(shard.device)] += shard.data.nbytes
                    if shard.data.size >= cells and arr is not eps:
                        whole.append({"device": str(shard.device), "shape": arr.shape, "dtype": str(arr.dtype)})
            records.append({"bytes": per_device, "whole": whole, "grid": grid.shape})
        return scan(*args, **kwargs)

    stage = nu.stage_forward_dispersion_x_slab

    def mutate_stage(mat, dt, spec, sg, mesh, kind, **kw):
        if mutation == "retain" and kind == "debye":
            retained.append(jnp.full(grid.shape, 2., dtype=jnp.float32))
        if mutation == "replicated" and kind == "debye":
            retained.append(jax.device_put(jnp.full(grid.shape, 2., dtype=jnp.float32),
                                           NamedSharding(mesh, P())))
        return stage(mat, dt, spec, sg, mesh, kind, **kw)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jax.lax, "scan", traced_scan)
        patch.setattr(nu, "stage_forward_dispersion_x_slab", mutate_stage)
        f = lambda e: _forward(sim, e, {})
        jax.block_until_ready(f(eps) if mode == "plain" else jax.grad(lambda e: jnp.sum(f(e) ** 2))(eps))
    assert records
    record = records[0]
    print("RESULT " + json.dumps(dict(record, mode=mode, version=jax.__version__)), flush=True)
    assert not record["whole"], f"whole-domain setup arrays: {record['whole']}"
    sizes = list(record["bytes"].values())
    assert sizes[0] - eps.nbytes <= 1.3 * min(sizes), record


def _vmap_local():
    sim = _model("mixed")
    eps, kwargs = _inputs(sim, "mixed")
    batch = jnp.stack([eps, eps * 1.1])
    f = lambda e: _forward(sim, e, kwargs)
    for member, single in zip(jax.vmap(f)(batch), batch):
        _within(member, f(single), "vmap member", poles=True)


def _child(mode, *args, devices=2, expected_error=None):
    env = {**os.environ, "JAX_PLATFORMS": "cpu",
           "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices}"}
    pythonpath = [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                  if p and not (Path(p) / "rfx").is_dir()]
    env["PYTHONPATH"] = os.pathsep.join([*pythonpath, str(ROOT)])
    run = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).resolve()),
                          mode, *map(str, args)], env=env, text=True,
                         capture_output=True, timeout=90)
    if expected_error:
        assert run.returncode != 0 and expected_error in run.stderr, run.stdout + run.stderr
    else:
        assert run.returncode == 0, run.stdout + run.stderr


_slow = pytest.mark.slow


@pytest.mark.parametrize("mode", ["plain", "grad"])
def test_no_whole_domain_array_when_the_loop_starts(mode):
    _child("memory", mode)


@_slow
@pytest.mark.parametrize("mutation", ["retain", "replicated"])
def test_a_retained_whole_domain_array_is_caught(mutation):
    _child("memory", "plain", mutation, expected_error="whole-domain setup arrays")


@pytest.mark.parametrize("case,devices", [("mixed", 2)] + [
    pytest.param(case, devices, marks=_slow)
    for case in ("mixed", "debye", "lorentz", "lossy", "occupancy", "sigma")
    for devices in (2, 3, 4) if (case, devices) != ("mixed", 2)
])
def test_record_and_eps_gradient_match_one_device(case, devices):
    _child("values", case, "None", 0, devices=devices)


@_slow
@pytest.mark.parametrize("checkpoint,warmup", [(2, 0), (2, 2), (None, 2)])
def test_checkpoint_and_warmup_match_one_device(checkpoint, warmup):
    _child("values", "mixed", checkpoint, warmup)


@pytest.mark.parametrize("transform", ["jvp", "vjp", "value_and_grad",
                                       pytest.param("stop_gradient", marks=_slow)])
def test_cross_trace_pattern(transform):
    _child("transforms", transform)


@pytest.mark.parametrize("devices", [2, 3])
def test_vmap_local_eps_matches_both_single_calls(devices):
    _child("vmap_local", devices=devices)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "values":
        _values(args[0], None if args[1] == "None" else int(args[1]), int(args[2]))
    else:
        {"memory": _memory, "transforms": _transforms, "vmap_local": _vmap_local}[command](*args)
