"""Synthetic ordinary-API fixtures with no recordings or datasets."""

import jax
import jax.numpy as jnp
import numpy as np

from rfx import Box, GaussianPulse, Simulation

from rfx.resumable import advance, finalize, initialize

MM = 1e-3
TOTAL_STEPS = 37
FREQUENCIES = np.asarray([5e9, 7e9], dtype=np.float32)


def model(*, graded=False, driven=True, wire=False, streaming=False, poles=False, opaque=False, cpml_layers=4,
          amplitude_kind="field", mu_r=1.0):
    extra = {"dz_profile": np.asarray([0.5, 0.5, *([1.0] * 19)]) * MM} if graded else {}
    sim = Simulation(freq_max=16e9, domain=(24 * MM, 22 * MM, 20 * MM), dx=MM,
                     boundary="cpml" if poles or streaming else "pec", cpml_layers=cpml_layers, **extra)
    sim.add_material("dielectric", eps_r=2.5, sigma=0.005, **({"mu_r": mu_r} if mu_r != 1.0 else {}))
    sim.add(Box((8 * MM, 8 * MM, 8 * MM), (16 * MM, 14 * MM, 10 * MM)), material="dielectric")
    if wire:
        sim.add(Box((9 * MM, 9 * MM, 8 * MM), (11 * MM, 13 * MM, 9 * MM)), material="pec")
        sim.add_port(position=(10 * MM, 11 * MM, 9 * MM), component="ez", extent=2 * MM,
                     impedance=50.0, direction="-x", waveform=GaussianPulse(f0=8e9, bandwidth=0.8))
    elif driven:
        waveform = (lambda t: jnp.exp(-((t - 8e-12) / 2e-12) ** 2)) if opaque else GaussianPulse(f0=8e9, bandwidth=0.8)
        sim.add_source((12 * MM, 11 * MM, 9 * MM), "ez", waveform=waveform, amplitude_kind=amplitude_kind)
    sim.add_probe((14 * MM, 11 * MM, 9 * MM), "ez")
    if poles:
        from rfx.materials.debye import DebyePole
        from rfx.materials.lorentz import lorentz_pole
        if poles in (True, "debye"):
            sim.add_material("debye", eps_r=2.0, debye_poles=[DebyePole(delta_eps=0.4, tau=1e-11)])
            sim.add(Box((9 * MM, 9 * MM, 8 * MM), (11 * MM, 13 * MM, 10 * MM)), material="debye")
        if poles in (True, "lorentz"):
            sim.add_material("lorentz", eps_r=2.0,
                             lorentz_poles=[lorentz_pole(delta_eps=0.3, omega_0=2 * np.pi * 4e9, delta=1e9)])
            sim.add(Box((14 * MM, 9 * MM, 8 * MM), (16 * MM, 13 * MM, 10 * MM)), material="lorentz")
    if streaming:
        sim.add_dft_plane_probe(axis="x", coordinate=14 * MM, component="ez", freqs=FREQUENCIES, name="plane")
        sim.add_flux_monitor(axis="x", coordinate=14 * MM, freqs=FREQUENCIES, name="flux")
        sim._time_recorded_dft_planes = {"plane"}
        sim.add_ntff_box((5 * MM, 5 * MM, 6 * MM), (19 * MM, 17 * MM, 12 * MM), freqs=FREQUENCIES)
    return sim


def sheet_model(*, graded=False, sigma_bulk=1e6, surface_impedance_f0=None):
    sim = model(graded=graded)
    solved_edge = 0.35 * MM
    sheet = Box((6 * MM - solved_edge, 6 * MM - solved_edge, 6 * MM),
                (18 * MM + solved_edge, 16 * MM + solved_edge, 6 * MM))
    sim.add_thin_conductor(sheet, sigma_bulk=sigma_bulk, surface_impedance_f0=surface_impedance_f0)
    return sim


def waveguide_model(*, graded=False):
    extra = {"dz_profile": np.asarray([1.0, 1.0, *([2.0] * 9)]) * MM} if graded else {}
    sim = Simulation(freq_max=12e9, domain=(60 * MM, 40 * MM, 20 * MM), dx=2 * MM,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=4, **extra)
    sim.add_waveguide_port(10 * MM, direction="+x", freqs=FREQUENCIES,
                          f0=7e9, bandwidth=0.8, probe_offset=3, ref_offset=1, name="port")
    sim.add_probe((25 * MM, 20 * MM, 10 * MM), "ez")
    return sim


def ordinary_kwargs(entry, *, wire=False):
    if entry == "run":
        return {"compute_s_params": False}
    return {"checkpoint": False, **({"port_s11_freqs": jnp.asarray(FREQUENCIES)} if wire else {})}


def parameterized_model(graded=False, streaming=False, wire=False, poles=False, cpml_layers=4, sheet=False,
                        amplitude_kind="field", mu_r=1.0):
    if sheet:
        sim = sheet_model(graded=graded)
    else:
        sim = model(graded=graded, streaming=streaming, wire=wire, poles=poles, cpml_layers=cpml_layers,
                    amplitude_kind=amplitude_kind, mu_r=mu_r)
    grid = sim._build_realized_grid()
    if graded:
        from rfx.model.graded_grid import position_to_index
        def index(position):
            return position_to_index(grid, position)
    else:
        index = grid.position_to_index
    if streaming and not poles:
        design_box = ((13 * MM, 9 * MM, 8 * MM), (15 * MM, 12 * MM, 10 * MM))
        lo, hi = (index(corner) for corner in design_box)
        shape = tuple(stop - start + 1 for start, stop in zip(lo, hi))
        parameters = {"design_eps_override": jnp.full(shape, 2.5, dtype=jnp.float32)}
        direction = {"design_eps_override": jnp.full(shape, 0.125, dtype=jnp.float32)}
        return sim, parameters, direction, {"design_box": design_box}
    lo = index((8 * MM, 8 * MM, 8 * MM))
    hi = index((16 * MM, 14 * MM, 10 * MM))
    cells = tuple(slice(start, stop) for start, stop in zip(lo, hi))
    parameters = {"eps_override": jnp.ones(grid.shape, dtype=jnp.float32).at[cells].set(2.5)}
    direction = {"eps_override": jnp.zeros(grid.shape, dtype=jnp.float32).at[cells].set(0.125)}
    return sim, parameters, direction, {}


def chain(prepared, lengths, parameters=None):
    continuation = initialize(prepared, parameters)
    chunks = []
    for length in lengths:
        continuation, chunk = advance(prepared, parameters, continuation, length)
        chunks.append(chunk)
    assert continuation.step == prepared.total_steps
    return continuation, tuple(chunks), finalize(prepared, continuation, chunks)


def zeros_tangent(tree):
    def zero(leaf):
        dtype = np.asarray(leaf).dtype
        return jnp.zeros_like(leaf) if np.issubdtype(dtype, np.inexact) else np.zeros(np.shape(leaf), dtype=jax.dtypes.float0)
    return jax.tree_util.tree_map(zero, tree)
