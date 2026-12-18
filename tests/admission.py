"""Public admission calls use u/g for uniform/graded meshes and 2 for two CPUs.

R and F select run and forward. S requests run with S extraction. L, M, W
and X select the lumped/wire, microstrip, waveguide and mixed calculators.
"""

import jax
import numpy as np
import pytest

DISTRIBUTED = ("R2u", "F2u", "R2g", "F2g")
S_PARAMS = ("Su", "Sg", "S2u", "S2g")
FREQS = np.array([7e9, 8e9])


def two_devices():
    """Use the logical host devices configured by the root conftest."""
    devices = jax.devices("cpu")[:2]
    assert len(devices) == 2
    return devices


def solve(sim, entry, **kwargs):
    """Call run (R), forward (F) or run with S extraction (S) on the supplied mesh."""
    options = dict(n_steps=2, skip_preflight=True)
    if "2" in entry:
        options["devices"] = two_devices()
    if entry.startswith("F"):
        options.update(checkpoint=False, distributed="2" in entry)
        return sim.forward(**(options | kwargs))
    if entry.startswith("S"):
        options.update(compute_s_params=True, s_param_freqs=FREQS)
    elif entry.startswith("R"):
        options["compute_s_params"] = False
    else:
        raise ValueError(entry)
    return sim.run(**(options | kwargs))


def forbid_steps(monkeypatch, *, allow_setup=False):
    """Fail at time-loop entry, including the scan bound by the slab driver."""
    from rfx.stepping import prepared, slab_wrap

    def forbidden(*args, **kwargs):
        pytest.fail("the time loop started before the refusal")

    if not allow_setup:
        monkeypatch.setattr(prepared, "advance", forbidden)
    monkeypatch.setattr(jax.lax, "scan", forbidden)
    monkeypatch.setattr(jax.lax, "while_loop", forbidden)
    monkeypatch.setitem(slab_wrap.run_steps.__kwdefaults__, "scan_loop", forbidden)


def measure(sim, entry, *, freqs=FREQS, skip_preflight=False):
    """Call the declared S entry directly, including the lumped/wire scan driver."""
    from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan

    if entry.startswith("L"):
        devices = two_devices() if "2" in entry else None
        return compute_lumped_wire_s_matrix_via_scan(
            sim, freqs, n_steps=2, devices=devices, skip_preflight=skip_preflight)
    if entry.startswith("W"):
        return sim.compute_waveguide_s_matrix(n_steps=2, normalize="flux" if entry == "Wg" else False,
                                              skip_preflight=skip_preflight)
    if entry.startswith("M"):
        return sim.compute_msl_s_matrix(n_steps=2, freqs=freqs)
    if entry == "X":
        return sim.compute_mixed_s_matrix(n_steps=2, freqs=freqs, skip_preflight=skip_preflight)
    return solve(sim, entry, s_param_freqs=freqs, skip_preflight=skip_preflight)


def port_scene(entry, *, bandwidth=.5, n_modes=1):
    """Register just the port families required by the requested S entry."""
    from rfx import GaussianPulse, Simulation

    profile = {"dz_profile": np.full(12, .001)} if entry.endswith("g") else {}
    sim = Simulation(12e9, (.030, .020, .012), dx=.001, cpml_layers=2,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"}, **profile)
    if entry.startswith("W"):
        for x, direction in ((.006, "+x"), (.024, "-x")):
            sim.add_waveguide_port(x, direction=direction, name=direction, f0=9e9,
                                   freqs=np.array([9e9, 10e9]), bandwidth=bandwidth,
                                   waveform="modulated_gaussian", n_modes=n_modes)
    else:
        pulse = GaussianPulse(f0=2.2e9, bandwidth=bandwidth)
        if entry.startswith("M") or entry == "X":
            sim.add_msl_port((.006, .010, 0.), width=.004, height=.002,
                             n_probe_offset=3, n_probe_spacing=2, n_probes=3, waveform=pulse)
        if not entry.startswith("M"):
            sim.add_port((.015, .010, .006), "ez", waveform=pulse)
    return sim
