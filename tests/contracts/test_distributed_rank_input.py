"""Every distributed executable passes mesh position as data (#1441).

CPU compilation also runs the SPMD partitioner: inspect compiled HLO, not
just StableHLO, where a device-identity operation can still be hidden.
Each group uses a fresh subprocess with the same two virtual host devices as root conftest,
with XLA dumping every optimized module, including eager and setup JITs.
"""
import os
from pathlib import Path
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, LorentzPole, Simulation, SnapshotSpec
from rfx.model import NominalProfile


CASES = [
    (lane, mode, boundary)
    for lane in ("uniform", "graded")
    for mode in ("run", "forward", "gradient")
    for boundary in ("pec", "cpml")
] + [("uniform", mode, "cpml") for mode in ("ntff", "debye", "lumped")] + [("uniform", "wire", "pec")] + [
    ("uniform", "lorentz", "cpml"),
    ("graded", "run-debye", "cpml"),
    ("graded", "forward-debye", "cpml"),
    ("graded", "gradient-debye", "cpml"),
    ("graded", "gradient-lorentz", "cpml"),
    ("graded", "gradient-sharded", "cpml"),
]

CASES += [(lane, "msl", "cpml") for lane in ("uniform", "graded")]


def model(lane, mode, boundary, stretch=0.):
    if mode == "msl":
        from tests.unit.runners.test_distributed_msl_ports import observed_scene
        return observed_scene("T1", lane, "laplace", 2)[0]
    material_kind = mode.split("-")[-1]
    mode = mode.split("-")[0]
    profile = np.full(15, 1e-3)
    if lane == "graded":
        profile[3:5] *= [0.9, 1.1]
    nominal = {}
    if mode == "widths":
        nominal = dict(nominal_profiles={"x": NominalProfile(profile, traced_cells=(6, 8))},
                       dt=1.2e-12, dt_min_cell=8e-4)
        profile = jnp.asarray(profile).at[6].add(stretch).at[7].add(-stretch)
    sim = Simulation(freq_max=15e9, domain=(15e-3, 7e-3, 7e-3), dx=1e-3,
                     boundary=boundary, cpml_layers=2, precision="float32", **nominal,
                     **({"dx_profile": profile} if lane == "graded" or mode in ("forward", "gradient") else {}))
    pos = (6e-3, 3e-3, 3e-3)
    if mode == "lumped":
        sim.add_port(pos, "ez", impedance=50)
    elif mode == "wire":
        sim.add_port(pos, "ez", impedance=50, extent=2e-3)
    else:
        amplitude = 1e-9 if material_kind == "sharded" else 1.
        sim.add_source(pos, "ez", amplitude_kind=("current" if material_kind == "sharded" else "field"),
                       waveform=lambda t: amplitude * jnp.cos(t * 2e10))
    sim.add_probe(pos, "ez")
    if mode in ("ntff", "farfield"):
        sim.add_ntff_box((3e-3, 2e-3, 2e-3), (12e-3, 5e-3, 5e-3), freqs=[5e9])
    if mode == "planes":
        sim.add_dft_plane_probe(axis="y", coordinate=3e-3, component="ez", freqs=[5e9])
    if mode == "flux":
        sim.add_flux_monitor(axis="y", coordinate=3e-3, freqs=[5e9])
    if mode == "moments":
        sim.add_current_moment_monitor((3e-3, 2e-3, 2e-3), (12e-3, 5e-3, 5e-3),
                                       block_size=2e-3, freqs=[5e9])
    if material_kind in ("debye", "lorentz"):
        sim.add_material("debye", eps_r=4.,
                         **({"debye_poles": [DebyePole(delta_eps=1., tau=1e-11)]}
                            if material_kind == "debye" else
                            {"lorentz_poles": [LorentzPole(omega_0=2*np.pi*8e9,
                                delta=2*np.pi*1e9, kappa=(2*np.pi*8e9)**2)]}))
        sim.add(Box((5e-3, 2e-3, 2e-3), (9e-3, 5e-3, 5e-3)), material="debye")
    if material_kind == "sharded":
        sim.add(Box((10e-3, 4e-3, 4e-3), (11e-3, 5e-3, 5e-3)), material="pec")
    return sim


PROGRAMS = [case for case in CASES if not case[1].startswith("forward")] + [
    ("uniform", "gradient-debye", "cpml"),
    ("graded", "gradient-checkpoint", "cpml"),
]
WORKERS = 3
PROGRAM_GROUPS = {
    **{f"existing-{k}": PROGRAMS[k::WORKERS] for k in range(WORKERS)},
    "record-join": [("uniform", kind, "cpml") for kind in
                    ("planes", "flux", "moments", "snapshots", "farfield")],
    "traced-widths": [("graded", "widths-debye", "cpml"), ("graded", "widths-lorentz", "cpml")],
}


def exercise_programs(group):
    devices = jax.devices("cpu")
    assert len(devices) == 2, devices
    for lane, mode, boundary in PROGRAM_GROUPS[group]:
        kwargs = dict(n_steps=4, devices=devices, skip_preflight=True)
        if mode.startswith("widths"):
            def stretched(stretch):
                trace = model(lane, mode, boundary, stretch).forward(distributed=True, **kwargs).time_series
                return jnp.sum(trace ** 2)

            value = jax.value_and_grad(stretched)(jnp.float32(1e-5))
            jax.block_until_ready(value)
            assert all(np.isfinite(np.asarray(a)).all() for a in value) and value[1] != 0
            print(f"completed {lane}-{mode}-{boundary}", flush=True)
            continue
        sim = model(lane, mode, boundary)
        if mode == "snapshots":
            kwargs["snapshot"] = SnapshotSpec(interval=1, components=("ez",))
        if mode == "farfield":
            from rfx.measurement.farfield import compute_far_field_jax

            def radiation(amplitude):
                scene = model(lane, mode, boundary)
                scene.add_source((7e-3, 3e-3, 3e-3), "ez", amplitude_kind="field",
                                 waveform=lambda t: amplitude*jnp.cos(t*2e10))
                result = scene.run(**kwargs)
                ff = compute_far_field_jax(result.ntff_data, result.ntff_box, scene._build_grid(),
                                           jnp.asarray([.4]), jnp.asarray([.3]))
                return jnp.sum(jnp.abs(ff.E_theta)**2 + jnp.abs(ff.E_phi)**2)

            value = jax.value_and_grad(radiation)(jnp.float32(1.))
            jax.block_until_ready(value)
            assert all(np.isfinite(np.asarray(a)).all() for a in value)
            print(f"completed {lane}-{mode}-{boundary}", flush=True)
            continue
        if mode.startswith("gradient"):
            grid = sim._build_nonuniform_grid()
            eps = jnp.full(grid.shape, 1.5, jnp.float32)
            overrides = {}
            if mode.endswith("sharded"):
                eps = sim.shard_distributed_override(eps)
                overrides = {name: sim.shard_distributed_override(
                    np.full(grid.shape, value, np.float32)) for name, value in
                    (("sigma_override", .01), ("pec_occupancy_override", .1))}
            if mode.endswith("checkpoint"):
                kwargs["checkpoint_every"] = 2

            def loss(design):
                trace = sim.forward(distributed=True, eps_override=design,
                                    **overrides, **kwargs).time_series
                return jnp.sum(trace ** 2)

            value = loss(eps)
            differentiated = jax.value_and_grad(loss)(eps)
            jax.block_until_ready((value, differentiated))
            assert all(np.isfinite(np.asarray(a)).all() for a in
                       jax.tree.leaves((value, differentiated)))
        else:
            if mode in ("lumped", "wire"):
                kwargs.update(compute_s_params=True, s_param_freqs=[5e9],
                              s_param_n_steps=4)
            result = sim.run(**kwargs)
            jax.block_until_ready((result.time_series, result.state, result.ntff_data))
        print(f"completed {lane}-{mode}-{boundary}", flush=True)


class DeviceIdentityError(AssertionError):
    """An optimized module in which a device asks for its own number."""


def assert_clean_dumps(directory):
    modules = sorted(directory.rglob("*after_optimizations*.txt"))
    assert modules, "no optimized XLA modules were dumped"
    violations = []
    for module in modules:
        text = module.read_text()
        for op in ("partition-id", "replica-id", "partition_id", "replica_id"):
            if op in text:
                violations.append(f"{module.name}: {op}")
    if violations:
        raise DeviceIdentityError("device identity in optimized modules:\n" + "\n".join(violations))
    assert any(" while(" in m.read_text() for m in modules), "no time loop was compiled"
    return len(modules)


KNOWN = pytest.mark.xfail(strict=True, raises=DeviceIdentityError, reason=(
    "bk-squared/rfx#3980: single operations on spread arrays in the gradient by cell widths ask for the device number"))


@pytest.mark.parametrize("group", [pytest.param(group, marks=KNOWN) if group == "traced-widths" else group
                                   for group in PROGRAM_GROUPS])
def test_distributed_programs_have_no_device_identity(tmp_path, record_property, group):
    """A persistent compilation cache would hide the optimized modules inspected by the test."""
    root = Path(__file__).resolve().parents[2]
    dump = tmp_path / "hlo"
    dump.mkdir()
    env = dict(os.environ, PYTHONPATH=str(root), JAX_PLATFORMS="cpu",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               XLA_FLAGS=f"--xla_force_host_platform_device_count=2 --xla_dump_to={dump}",
               JAX_ENABLE_COMPILATION_CACHE="false")
    started = time.monotonic()
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", group],
                         cwd=root, env=env, capture_output=True, text=True, timeout=240)
    elapsed = time.monotonic() - started
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("completed ") == len(PROGRAM_GROUPS[group]), run.stdout
    count = assert_clean_dumps(dump)
    record_property("wall_seconds", elapsed)
    record_property("optimized_dump_files", count)
    print(f"{group}: {len(PROGRAM_GROUPS[group])} programs; {count} optimized dump files; {elapsed:.2f} s")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] == "--worker" and sys.argv[2] in PROGRAM_GROUPS, sys.argv
    exercise_programs(sys.argv[2])
