"""Shared port loads must precede drives on both sides of a device split."""

import os
from pathlib import Path
import subprocess
import sys


def test_distributed_loaded_dispersive_drive_uses_four_cell_mean(monkeypatch):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pytest
    from rfx import Box, DebyePole, Simulation
    from rfx.core.yee import EPS_0
    from rfx.sources import port_drive

    devices = jax.devices('cpu')[:2]
    if len(devices) < 2:
        pytest.skip('requires two CPU devices')
    sim = Simulation(freq_max=8e9, domain=(.008, .008, .008), dx=.001,
                     boundary='pec', cpml_layers=0)
    sim.add_material('slab', eps_r=4., debye_poles=[DebyePole(1., 1e-11)])
    sim.add(Box((.004, 0., 0.), (.008, .008, .008)), material='slab')
    for resistance in (50., 75.):
        sim.add_port((.004, .004, .004), 'ez', impedance=resistance, waveform=jnp.ones_like)
    original = port_drive.port_drive_waveform
    seen = []

    def capture(grid, cell, component, excitation, n_steps, materials, **kwargs):
        result = original(grid, cell, component, excitation, n_steps, materials, **kwargs)
        seen.append((grid.dt, kwargs['sigma_port'], np.asarray(result)))
        return result

    monkeypatch.setattr(port_drive, 'port_drive_waveform', capture)
    sim.run(n_steps=2, devices=devices, skip_preflight=True, compute_s_params=False)
    assert len(seen) == 2
    dt = seen[0][0]
    beta = EPS_0 * .5 * dt / (2e-11 + dt)
    sigma = (1 / 50. + 1 / 75.) / .001
    cb = dt / (EPS_0 * 2.5 + beta + sigma * dt / 2)
    for (_, stamp, waveform), resistance in zip(seen, (50., 75.)):
        assert stamp == pytest.approx(1 / (resistance * .001))
        np.testing.assert_allclose(waveform, cb / (resistance * .001**2), rtol=2e-6)


def test_shared_edge_ports_match_one_device():
    env = dict(os.environ, JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=2")
    env["PYTHONPATH"] = (str(Path(__file__).resolve().parents[3]) + os.pathsep
                         + env.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
                            env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)


def _compare_shared_ports():
    """The parity comparison requires two devices because a one-device fallback would invalidate the witness."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from rfx import Box, Simulation

    devices = jax.devices("cpu")
    assert len(devices) == 2
    for wire in (False, True):
        sim = Simulation(freq_max=8e9, domain=(.008, .008, .008), dx=.001,
                         boundary="pec", cpml_layers=0)
        sim.add_material("slab", eps_r=4.)
        sim.add(Box((.004, 0., 0.), (.008, .008, .008)), material="slab")
        for impedance in (50., 75.):
            sim.add_port((.004, .004, .004), "ez", impedance=impedance,
                         waveform=jnp.ones_like, **({"extent": .002} if wire else {}))
        sim.add_probe((.004, .004, .004), "ez")
        kw = dict(n_steps=12, skip_preflight=True, compute_s_params=False)
        reference = sim.run(**kw)
        actual = sim.run(devices=devices, **kw)
        assert len(actual.time_series.devices()) == 2, actual.time_series.devices()
        pairs = [(reference.time_series, actual.time_series)]
        pairs += [(getattr(reference.state, c), getattr(actual.state, c))
                  for c in ("ex", "ey", "ez", "hx", "hy", "hz")]
        errors = []
        for expected, observed in pairs:
            expected, observed = np.asarray(expected), np.asarray(observed)
            peak = np.max(np.abs(expected))
            error = np.max(np.abs(observed - expected))
            assert error <= 1e-4 * peak, (wire, error, peak)
            errors.append(float(error / peak) if peak else 0.)
        print(f"wire={wire} first_E={actual.time_series[0, 0]} "
              f"max_relative_peak_error={max(errors):.9g}")

    firsts = {}
    for source_first in (True, False):
        sim = Simulation(freq_max=8e9, domain=(.008, .008, .008), dx=.001,
                         boundary="cpml", cpml_layers=2)
        pos = (.004, .004, .004)
        declare = [lambda: sim.add_source(pos, "ez", waveform=jnp.ones_like,
                                          amplitude_kind="current"),
                   lambda: sim.add_port(pos, "ez", impedance=50.,
                                        waveform=jnp.zeros_like)]
        for step in (declare if source_first else declare[::-1]):
            step()
        sim.add_probe(pos, "ez")
        kw = dict(n_steps=4, skip_preflight=True, compute_s_params=False)
        one = float(np.asarray(sim.run(**kw).time_series)[0, 0])
        two_run = sim.run(devices=devices, **kw)
        assert len(two_run.time_series.devices()) == 2
        two = float(np.asarray(two_run.time_series)[0, 0])
        assert abs(two - one) <= 3e-7 * abs(one), (source_first, one, two)
        firsts[source_first] = two
    assert abs(firsts[True] - firsts[False]) <= 3e-7 * abs(firsts[False]), firsts
    print(f"soft source first_E by declaration order: {firsts}")

if __name__ == "__main__":
    _compare_shared_ports()
