"""Pole polarization follows float32 Yee fields even with JAX x64 enabled."""

import jax
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.core.yee import init_materials
from rfx.differentiable_material_fit import differentiable_material_fit
from rfx.grid import Grid
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole
from rfx.measurement.probes import extract_s_matrix, extract_s_matrix_wire
from rfx.sources.sources import LumpedPort, WirePort
from rfx.stepping import probe_loop, uniform_loop


class CarryChecked(Exception):
    pass


@pytest.mark.parametrize("kind", ["debye", "lorentz"])
@pytest.mark.parametrize("entry", ["lumped", "wire", "fit"])
def test_polarization_follows_fields(monkeypatch, entry, kind):
    mesh = dict(freq_max=16e9, domain=(.012, .008, .008), dx=.001, cpml_layers=0)
    freqs = np.array([9e9, 12e9, 15e9])
    pulse = GaussianPulse(f0=12e9, bandwidth=1.)
    pos = (.003, .004, .004)

    def check(state, polarization):
        assert state.ez.dtype == np.float32
        assert {a.dtype for a in jax.tree.leaves(polarization)} == {state.ez.dtype}
        raise CarryChecked

    def check_eager(*args, **kwargs):
        check(kwargs["state"], kwargs[kind + "_state"])

    setup = uniform_loop._build_step_setup

    def check_fit(*args, **kwargs):
        carry = setup(*args, **kwargs).carry_init
        check(carry["fdtd"], carry[kind])

    def factory(eps, debye, lorentz):
        sim = Simulation(**mesh, boundary="pec")
        sim.add_material("dut", eps_r=eps, debye_poles=debye, lorentz_poles=lorentz)
        sim.add(Box((.005, .001, .001), (.007, .007, .007)), material="dut")
        sim.add_port(pos, "ez", waveform=pulse)
        sim.add_probe((.009, .004, .004), "ez")
        return sim

    with jax.enable_x64(True), pytest.raises(CarryChecked):
        if entry == "fit":
            monkeypatch.setattr(uniform_loop, "_build_step_setup", check_fit)
            differentiable_material_fit(
                factory, np.zeros((1, 1, len(freqs)), complex), freqs,
                n_debye_poles=int(kind == "debye"), n_lorentz_poles=int(kind == "lorentz"),
                n_iterations=1, verbose=False)
        else:
            monkeypatch.setattr(probe_loop, "run_probe_loop", check_eager)
            grid = Grid(**mesh)
            mask = np.zeros(grid.shape, bool)
            mask[5:8, 1:7, 1:7] = True
            omega = 2 * np.pi * 13e9
            pole = (DebyePole(delta_eps=1., tau=1e-11) if kind == "debye" else
                    LorentzPole(omega_0=omega, delta=.1 * omega, kappa=omega**2))
            spec = {kind + "_spec": ([pole], [mask])}
            if entry == "wire":
                port = WirePort(start=(.003, .004, .003), end=(.003, .004, .005),
                                component="ez", impedance=50., excitation=pulse)
                extract_s_matrix_wire(grid, init_materials(grid.shape), [port], freqs, 96, **spec)
            else:
                port = LumpedPort(position=pos, component="ez", impedance=50., excitation=pulse)
                extract_s_matrix(grid, init_materials(grid.shape), [port], freqs, 96, **spec)
