import math

import pytest

from rfx import Box, Simulation


@pytest.mark.parametrize('direction', ['+x', '-x', '+y', '-y'])
def test_auto_ladder_samples_substrate_above_feed(direction):
    dx = .001
    height = .002
    frequency = 5e9
    sim = Simulation(domain=(.030, .030, .010), dx=dx, freq_max=frequency,
                     boundary='cpml', cpml_layers=3)
    sim.add_material('substrate', eps_r=4.0)
    sim.add(Box((0, 0, .0025), (.030, .030, .004)), material='substrate')
    sim.add_msl_port((.015, .015, .002), width=.004, height=height,
                     direction=direction, name='p')
    wavelength = 299792458.0 / frequency / math.sqrt(4.0)
    near, span = sim._msl_auto_probe_lengths['p']
    assert near == pytest.approx(wavelength / (4 * math.pi))
    assert span == pytest.approx(wavelength / 8)


def test_clearance_layout_proxy_uses_highest_frequency():
    from rfx.preflight.msl import msl_min_probe_clearance

    for frequency in (5e9, 10e9):
        expected = 2.998e8 / (4 * frequency * math.sqrt(5.0))
        assert msl_min_probe_clearance(frequency) == pytest.approx(expected)


@pytest.mark.parametrize('direction', ['+x', '-x', '+y', '-y'])
def test_declared_substrate_faces_are_bracketed_on_z(direction):
    sim = Simulation(domain=(.030, .030, .010), dx=.001, freq_max=5e9,
                     boundary='cpml', cpml_layers=3)
    sim.add_msl_port((.015, .015, .002), width=.004, height=.0024,
                     direction=direction, name='p')
    faces = sim._msl_declared_face_geometry(sim._msl_ports[0], sim._build_realized_grid())
    assert faces['ground'] == pytest.approx(.002)
    assert faces['trace'] == pytest.approx(.0044)
    assert faces['frac'] == pytest.approx(.4)
    assert faces['declared_n_above'] == 3
