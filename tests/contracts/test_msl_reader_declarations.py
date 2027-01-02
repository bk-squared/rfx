"""What is declared at a microstrip port's first probe chooses its reader, whatever the declared value."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, LorentzPole, Simulation
from rfx.errors import RfxRefusal

MM = 1e-3
LINE = Box((0., 0., 0.), (12 * MM, 6 * MM, MM))
BESIDE = Box((2 * MM, 4.5 * MM, MM), (12 * MM, 5.25 * MM, MM))


def _material(**given):
    def declare(sim):
        sim.add_material("line", eps_r=3., **given)
        sim.add(LINE, material="line")
    return declare


CASES = {
    "chi3": (lambda a: _material(chi3=a), 0., 1e-14, "voltage_current", True),
    "debye": (lambda a: _material(debye_poles=[DebyePole(delta_eps=a, tau=1e-11)]), 0., 1e-7, "voltage_current", True),
    "lorentz": (lambda a: _material(lorentz_poles=[LorentzPole(omega_0=1e11, delta=1e9, kappa=a)]), 0., 1e12,
                "voltage_current", True),
    "sigma": (lambda a: _material(sigma=a), 0., 1e-7, "mode_overlap", False),
    "film": (lambda a: lambda sim: sim.add_thin_conductor(BESIDE, sigma_bulk=a, thickness=1e-6), 0., 1e-3,
             "voltage_current", False),
    "wall": (lambda a: lambda sim: sim.add_wall_loss(sigma_bulk=a, f0=6e9, faces=("z_lo",)), 5.8e7, 5.8000001e7,
             "voltage_current", True),
    "sheet": (lambda a: lambda sim: sim.add_thin_conductor(BESIDE, sigma_bulk=5.8e7, surface_impedance_f0=a),
              6e9, 6.0000001e9, "voltage_current", True),
}


def _line(*declarations):
    sim = Simulation(freq_max=12e9, domain=(12 * MM, 6 * MM, 3 * MM), dx=.25 * MM, precision="float64",
                     snap="declared", boundary="pec", cpml_layers=0)
    sim.add_material("base", eps_r=3.)
    sim.add(LINE, material="base")
    for declare in declarations:
        declare(sim)
    sim.add(Box((2 * MM, 2 * MM, MM), (12 * MM, 4 * MM, MM)), material="pec")
    sim.add_msl_port((2 * MM, 3 * MM, 0.), width=2 * MM, height=MM, direction="+x", impedance=50., mode="uniform",
                     eps_r_sub=3., n_probe_offset=8, n_probe_spacing=2, n_probes=3)
    return sim


def _read(sim):
    result = sim.compute_msl_s_matrix(freqs=np.array([5e9, 9e9]), n_steps=100)
    return result.S[0, 0], result.wave_reader


@pytest.mark.parametrize("name", CASES)
def test_one_declaration_keeps_one_reader(name):
    declared, first, near, expected, batches = CASES[name]
    readers = []

    def read(value):
        s, reader = _read(_line(declared(value)))
        readers.append(reader)
        return s

    with jax.enable_x64():
        alone = np.array([read(first), read(near)])
        atol = 1e-4 * np.abs(alone).max()
        np.testing.assert_allclose(alone[1], alone[0], rtol=0, atol=atol)
        np.testing.assert_allclose(jax.jvp(read, (first,), (1.,))[0], alone[0], rtol=0, atol=atol)
        if batches:
            np.testing.assert_allclose(jax.vmap(read)(jnp.array([first, near])), alone, rtol=0, atol=atol)
        assert set(readers) == {expected}


@pytest.mark.parametrize("element", [dict(R=0., C=1e-13), dict(R=1e-3, C=1e-13), dict(R=50., L=0.),
                                     dict(R=50., L=1e-15)])
def test_an_element_beside_the_probe_is_refused_whatever_its_value(element):
    with jax.enable_x64(), pytest.raises(RfxRefusal, match="add_lumped_rlc"):
        _read(_line(lambda sim: sim.add_lumped_rlc((4 * MM, 5 * MM, .5 * MM), "ez", topology="series", **element)))


def test_a_linear_material_and_a_kerr_block_elsewhere_keep_the_mode():
    def elsewhere(sim):
        sim.add_material("block", eps_r=3., chi3=0.)
        sim.add(Box((9 * MM, 0., 0.), (12 * MM, 6 * MM, MM)), material="block")

    def covered(sim):
        _material(chi3=0.)(sim)
        sim.add_material("linear", eps_r=3.)
        sim.add(LINE, material="linear")

    with jax.enable_x64():
        for declarations in ((), (elsewhere,), (covered,)):
            assert _read(_line(*declarations))[1] == "mode_overlap"


def test_a_saved_design_keeps_the_reader_of_a_given_zero():
    from rfx.interop import design_to_dict, simulation_from_design

    with jax.enable_x64():
        for given, expected in (({}, "mode_overlap"), ({"chi3": 0.}, "voltage_current")):
            saved = design_to_dict(_line(_material(**given)))
            assert _read(simulation_from_design(saved))[1] == expected
