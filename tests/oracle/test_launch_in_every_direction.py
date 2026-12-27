"""A launch turned to another axis, or mirrored, sends the same wave one way."""
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec

MM = 1e-3
FREQS = np.array([6.5e9, 7e9, 7.5e9])
DIRECTIONS = ("+x", "-x", "+y", "-y", "+z", "-z")


def guide_scene(direction, *, dx=2 * MM, graded=False):
    """A TE10 port in the middle of an empty guide and one probe 30 mm to either side of it."""
    axis = "xyz".index(direction[1])
    wide, high = (a for a in range(3) if a != axis)
    domain, faces = [0.0] * 3, {a: "pec" for a in "xyz"}
    domain[axis], domain[wide], domain[high] = 120 * MM, 30 * MM, 6 * MM
    faces[direction[1]] = "cpml"
    profile = {f"d{direction[1]}_profile": np.full(round(domain[axis] / dx), dx)} if graded else {}
    sim = rfx.Simulation(domain=tuple(domain), freq_max=8e9, dx=dx, cpml_layers=round(24 * MM / dx),
                         boundary=BoundarySpec(**faces), **profile)
    sim.add_waveguide_port(60 * MM, direction=direction, mode=(1, 0), mode_type="TE", f0=7e9, bandwidth=.25, freqs=FREQS)
    for along in (30 * MM, 90 * MM):
        point = [0.0] * 3
        point[axis], point[wide], point[high] = along, 15 * MM, 3 * MM
        sim.add_probe(tuple(point), "e" + "xyz"[high])
    return sim


def coax_scene(face):
    """An open pin on a PTFE line and three probes; the bottom face is the mirror image of the top one."""
    length = 42 * MM

    def height(z):
        return z if face == "top" else length - z

    sim = rfx.Simulation(domain=(12 * MM, 12 * MM, length), freq_max=18e9, dx=.5 * MM, cpml_layers=8)
    sim.add_coaxial_port((6 * MM, 6 * MM, height(6 * MM)), face=face, pin_length=2 * MM)
    for z in (3 * MM, 12 * MM, 20 * MM):
        sim.add_probe((7.5 * MM, 6 * MM, height(z)), "ex")
    return sim


def _records(sim, steps):
    result = sim.run(n_steps=steps, compute_s_params=False)
    return np.asarray(result.time_series, dtype=float), float(result.dt)


def _ahead_and_behind(direction, graded):
    rows, dt = _records(guide_scene(direction, graded=graded), 2400)
    low, high = rows.T
    return (high, low, dt) if direction[0] == "+" else (low, high, dt)


def _spectrum(record, dt, freqs=FREQS):
    return np.exp(-2j * np.pi * dt * np.outer(freqs, np.arange(len(record)))) @ record


@pytest.mark.parametrize("graded", [False, True])
def test_a_guide_port_sends_the_same_wave_in_every_direction(graded):
    reference, _, dt = _ahead_and_behind("+x", graded)
    expected = _spectrum(reference, dt)
    for direction in DIRECTIONS:
        ahead, behind, step = _ahead_and_behind(direction, graded)
        assert step == dt
        sent = _spectrum(ahead, dt)
        assert np.all(np.abs(_spectrum(behind, dt)) <= 1e-3 * np.abs(sent)), f"{direction}: part of the wave goes backwards"
        np.testing.assert_allclose(sent / expected, 1.0, rtol=0, atol=1e-4, err_msg=direction)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_the_planes_of_a_guide_port_are_ordered_along_its_direction(direction):
    axis = "xyz".index(direction[1])
    domain = [30 * MM, 30 * MM, 30 * MM]
    domain[axis] = 120 * MM
    first, second = (70 * MM, 90 * MM) if direction[0] == "+" else (50 * MM, 30 * MM)

    def declare(reference, probe):
        sim = rfx.Simulation(domain=tuple(domain), freq_max=8e9, dx=2 * MM)
        sim.add_waveguide_port(60 * MM, direction=direction, mode=(1, 0), freqs=FREQS,
                               reference_plane=reference, probe_plane=probe)

    declare(first, second)
    declare(first, first)
    with pytest.raises(ValueError, match="lies behind reference_plane"):
        declare(second, first)


def test_the_two_faces_of_a_coaxial_port_send_mirrored_waves():
    freqs = np.array([8e9, 12e9, 16e9])
    top, bottom = (_spectrum(*_records(coax_scene(face), 3000), freqs) for face in ("top", "bottom"))
    assert np.all(np.abs(bottom) > 0)
    np.testing.assert_allclose(top / bottom, 1.0, rtol=0, atol=1e-3)
