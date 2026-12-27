"""A pin of known radius in a medium with Debye or Lorentz poles or conductivity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, GaussianPulse, LorentzPole, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import init_materials
from rfx.grid import Grid
from rfx.materials.debye import init_debye
from rfx.materials.lorentz import init_lorentz
from rfx.materials.lorentz import drude_pole, lorentz_pole_map
from rfx.errors import RfxRefusal
from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
from rfx.sources.sources import WirePort, setup_wire_port


D = 1e-3
STEPS = 160
FREQS = np.array([4e9, 6e9, 8e9])
LANES = (
    "run_uniform", "fwd_uniform", "run_nonuniform", "fwd_nonuniform",
    "run_distributed", "fwd_distributed", "run_distributed_nu", "fwd_distributed_nu",
    "s_matrix_scan", "s_matrix_scan_nu", "topology_optimize",
)


def scene(kind, *, graded=False, near=False, component="ez"):
    profiles = {}
    if graded:
        widths = np.full(12, D)
        widths[9:11] = [.9*D, 1.1*D]
        profiles["dx_profile"] = widths
    sim = Simulation(freq_max=15e9, domain=(12*D, 10*D, 8*D), dx=D,
                     boundary="pec", cpml_layers=0, **profiles)
    poles = {}
    if kind == "drude":
        poles["lorentz_poles"] = [drude_pole(omega_p=0., gamma=1e9)]
    elif kind == "lorentz":
        poles["lorentz_poles"] = [LorentzPole(omega_0=2*np.pi*12e9, delta=1e9, kappa=0.)]
    elif kind == "debye":
        poles["debye_poles"] = [DebyePole(delta_eps=0., tau=1e-11)]
    sim.add_material("block", eps_r=2., **poles)
    lo, hi = ((4*D, 3*D, 3*D), (5*D, 4*D, 4*D)) if near else (
        (8*D, 6*D, 2*D), (11*D, 8*D, 6*D))
    sim.add(Box(lo, hi), material="block")
    sim.add_port((3*D, 3*D, 3*D), component, extent=2*D, impedance=50.,
                 radius=.1*D, waveform=GaussianPulse(f0=6e9, bandwidth=.9))
    sim.add_probe((4*D, 3*D, 4*D), component)
    return sim


def records(result):
    return tuple(np.stack([np.asarray(record[name]) for name in ("V", "I", "V_port")], axis=1)
                 for record in result.sparam_time_records)


def solve(sim, lane, monkeypatch):
    if lane == "topology_optimize":
        from rfx.topology import TopologyDesignRegion, topology_optimize
        captured = []

        def objective(result):
            for record in result.sparam_time_records:
                jax.debug.callback(lambda a: captured.append(np.asarray(a)),
                                   jnp.stack([record[name] for name in ("V", "I", "V_port")], axis=1))
            return jnp.mean(result.time_series**2)

        region = TopologyDesignRegion((8*D, D, D), (9*D, 2*D, 2*D),
                                      material_bg="air", material_fg="air", filter_radius=None)
        topology_optimize(sim, region, objective, n_iterations=1, jit=False,
                          verbose=False, skip_preflight=True)
        jax.effects_barrier()
        assert captured
        return tuple(captured)
    if lane.startswith("s_matrix_scan"):
        from rfx.runners import nonuniform
        captured = []
        owner = nonuniform if lane.endswith("_nu") else sim
        name = "run_nonuniform_path" if lane.endswith("_nu") else "_forward_from_materials"
        original = getattr(owner, name)

        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            rs = result["sparam_time_records"] if isinstance(result, dict) else result.sparam_time_records
            captured.extend(np.stack([np.asarray(r[n]) for n in ("V", "I", "V_port")], axis=1) for r in rs)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(owner, name, observe)
            compute_lumped_wire_s_matrix_via_scan(sim, FREQS, n_steps=STEPS, skip_preflight=True)
        assert captured
        return tuple(captured)
    distributed = "distributed" in lane
    options = dict(n_steps=STEPS, skip_preflight=True)
    if distributed:
        options["devices"] = jax.devices("cpu")[:2]
        assert len(options["devices"]) == 2
    if lane.startswith("run"):
        result = sim.run(**options, compute_s_params=False)
    else:
        result = sim.forward(**options, checkpoint=False, distributed=distributed)
    return records(result)


def assert_records(expected, actual):
    assert len(expected) == len(actual) > 0
    for reference, value in zip(expected, actual, strict=True):
        assert reference.shape == value.shape
        assert np.isfinite(reference).all() and np.isfinite(value).all()
        for channel in range(reference.shape[1]):
            a, b = reference[:, channel].astype(float), value[:, channel].astype(float)
            peak = np.abs(a)
            assert np.max(peak) > 0, ("unexcited V/I channel", channel)
            allowance = 1.2e-7*np.cumsum(peak)
            error = np.abs(a-b)
            assert np.all(error <= allowance), (
                "pole-media accumulated V/I law", channel,
                int(np.argmax(error-allowance)), float(np.max(error-allowance)))
            fa, fb = np.fft.rfft(a), np.fft.rfft(b)
            assert np.max(np.abs(fa-fb)) <= 1e-4*np.max(np.abs(fa)), (
                "pole-media V/I DFT law", channel)


@pytest.mark.parametrize("lane", LANES)
@pytest.mark.parametrize("kind", ["drude", "lorentz", "debye"])
def test_remote_zero_strength_pole_matches_eps_infinity(lane, kind, monkeypatch):
    graded = "nonuniform" in lane or lane.endswith("_nu")
    expected = solve(scene("plain", graded=graded), lane, monkeypatch)
    actual = solve(scene(kind, graded=graded), lane, monkeypatch)
    assert_records(expected, actual)


@pytest.mark.parametrize("lane", LANES[:8])
@pytest.mark.parametrize("kind", ["debye", "lorentz"])
def test_pole_beside_the_pin_edge_runs_on_every_lane(lane, kind, monkeypatch):
    graded = "nonuniform" in lane or lane.endswith("_nu")
    expected = solve(scene("plain", graded=graded, near=True), lane, monkeypatch)
    assert_records(expected, solve(scene(kind, graded=graded, near=True), lane, monkeypatch))


def board(kind, graded, *, plain_box=False):
    sim = scene(kind, graded=graded)
    sim.add(Box((D, D, 2*D), (6*D, 6*D, 6*D)), material="block")
    if plain_box:
        sim.add_material("plain", eps_r=2.)
        sim.add(Box((2*D, 2*D, 2*D), (4*D, 4*D, 6*D)), material="plain")
    return sim


@pytest.mark.parametrize("lane", LANES[4:8])
@pytest.mark.parametrize("kind", ["debye", "lorentz"])
def test_several_devices_refuse_a_pole_on_the_pin_by_the_finished_cells(lane, kind, monkeypatch):
    graded = lane.endswith("_nu")
    with pytest.raises(NotImplementedError, match=r"radius at port\[0\].*pin edge \(3, 3, 3\).*Use one device"):
        solve(board(kind, graded), lane, monkeypatch)
    assert all(np.isfinite(r).all() for r in solve(board(kind, graded, plain_box=True), lane, monkeypatch))


MEDIA = {
    "debye": (dict(debye_poles=[DebyePole(delta_eps=2., tau=1/(2*np.pi*10e9))]), 3 - 1j),
    "lorentz": (dict(lorentz_poles=[LorentzPole(
        omega_0=2*np.pi*25e9, delta=5e9, kappa=(2*np.pi*25e9)**2)]),
        2 + 25e9**2 / (25e9**2 - 10e9**2 + 1j*10e9*5e9/np.pi)),
}


def pin_impedance(medium, graded):
    h, dx, n = 1.5e-3, .5e-3, 18
    widths = dict(dx_profile=np.full(n, dx), dy_profile=np.full(n, dx)) if graded else {}
    sim = Simulation(freq_max=30e9, domain=(n*dx, n*dx, h), dx=dx, cpml_layers=12,
                     boundary=BoundarySpec(x="cpml", y="cpml", z="pec"), **widths)
    sim.add_material("medium", **medium)
    sim.add(Box((-1, -1, -1), (1, 1, 1)), material="medium")
    sim.add_port((n*dx/2, n*dx/2, 0.), "ez", extent=h, radius=.05e-3,
                 waveform=GaussianPulse(f0=11e9, bandwidth=.9))
    s = np.asarray(sim.run(n_steps=1100, skip_preflight=True, compute_s_params=True,
                           s_param_freqs=np.array([10e9])).s_params).item()
    return 50*(1 + s)/(1 - s)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("kind", ["debye", "lorentz"])
def test_pin_in_a_dispersive_medium_equals_the_constant_medium_of_that_frequency(kind, graded):
    poles, eps = MEDIA[kind]
    dispersive = pin_impedance(dict(eps_r=2., **poles), graded)
    constant = pin_impedance(dict(eps_r=eps.real, sigma=-eps.imag*2*np.pi*10e9*8.8541878128e-12), graded)
    assert abs(dispersive - constant) <= 1e-3*abs(constant)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("kind", ["debye", "drude", "lorentz"])
def test_edges_beside_the_pin_hold_a_quarter_of_its_pole(graded, kind):
    grid = (scene("plain", graded=True)._build_nonuniform_grid() if graded else
            Grid(freq_max=30e9, domain=(.008,) * 3, dx=D, cpml_layers=0))
    port = WirePort((.004, .004, .002), (.004, .004, .005), "ez", radius=.0001)
    materials = setup_wire_port(grid, port, init_materials(grid.shape))
    mask = jnp.zeros(grid.shape, bool).at[2:4, 2:4, :].set(True)

    def strength(mats):
        if kind == "debye":
            coeffs, _ = init_debye([DebyePole(delta_eps=1., tau=1e-11)], mats, grid.dt, mask=mask, grid=grid)
            return np.asarray(coeffs.beta[2][0])
        pole = (drude_pole(omega_p=2*np.pi*6e9, gamma=1e9) if kind == "drude" else
                LorentzPole(omega_0=2*np.pi*6e9, delta=1e9, kappa=(2*np.pi*3e9)**2))
        coeffs, _ = init_lorentz([pole], mats, grid.dt, mask=mask, grid=grid)
        return np.asarray(coeffs.c[2][0])

    held, bare = strength(materials), strength(init_materials(grid.shape))
    added = np.zeros_like(bare)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        added[4 + di, 4 + dj, 2:5] = bare[4, 4, 2:5]/4
    assert bare[4, 4, 3] > 0
    np.testing.assert_allclose(held, bare + added, rtol=3e-7, atol=0)
    with pytest.raises(NotImplementedError, match="rebuild the port with setup_wire_port"):
        strength(materials._replace(mu_r_wire=tuple(materials.mu_r_wire)))


@pytest.mark.parametrize("graded", [False, True])
def test_traced_pole_geometry_over_the_pin_equals_the_concrete_one(graded):
    def forward(radius):
        sim = scene("plain", graded=graded)
        sim.add_material("lossy", eps_r=2., debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
        sim.add(Sphere((3*D, 3*D, 4*D), radius), material="lossy")
        return sim.forward(n_steps=STEPS, skip_preflight=True).time_series

    concrete, traced = np.asarray(forward(2.2*D)), np.asarray(jax.jit(forward)(2.2*D))
    assert np.max(np.abs(traced - concrete)) <= 1e-5*np.max(np.abs(concrete))


def test_a_pole_that_varies_in_space_is_refused_on_the_pin():
    sim = scene("plain")
    sim.add_material("varying", eps_r=2., lorentz_poles=[
        lorentz_pole_map(lambda x, y, z: 1. + x/D, 2*np.pi*12e9, 1e9)])
    sim.add(Box((D, D, 2*D), (6*D, 6*D, 6*D)), material="varying")
    with pytest.raises(NotImplementedError, match=r"radius at port\[0\].*varies in space"):
        sim.run(n_steps=1, compute_s_params=False, skip_preflight=True)


def test_mixed_s_matrix_cannot_build_the_wire_only_scene():
    with pytest.raises(RfxRefusal, match="needs at least one add_msl_port"):
        scene("drude").compute_mixed_s_matrix(freqs=FREQS, n_steps=STEPS, skip_preflight=True)


@pytest.mark.slow
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("kind", ["debye", "drude", "lorentz"])
def test_pin_at_material_edge_matches_full_polarization_traces(graded, kind, monkeypatch):
    from rfx.model import pole_support

    mesh = dict(dz_profile=np.array([.0009, .0011] + [.001] * 6)) if graded else {}
    omega = 2 * np.pi * 20e9
    pole = dict(debye=dict(debye_poles=[DebyePole(2., 1e-11)]),
                drude=dict(lorentz_poles=[drude_pole(omega, 1e9)]),
                lorentz=dict(lorentz_poles=[LorentzPole(omega, 5e9, omega**2)]))[kind]

    def run():
        sim = Simulation(freq_max=15e9, domain=(.010, .010, .008), dx=.001,
                         boundary="pec", cpml_layers=0, **mesh)
        sim.add_material("block", eps_r=2., **pole)
        sim.add(Box((.002, .002, .001), (.004, .004, .006)), material="block")
        sim.add_port((.004, .004, .002), "ez", extent=.003, impedance=50., radius=.0001,
                     waveform=GaussianPulse(f0=6e9, bandwidth=.9))
        sim.add_probe((.005, .004, .003), "ez")
        result = sim.forward(n_steps=220, skip_preflight=True, checkpoint=False)
        return (np.asarray(result.time_series), *records(result))

    local = run()
    monkeypatch.setattr(pole_support, "mask_support", lambda shape, *a, **kw: pole_support.full_box(shape))
    assert_records(run(), local)
