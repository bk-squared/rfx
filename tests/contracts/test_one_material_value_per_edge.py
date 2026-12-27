"""A point current and a point probe can be exchanged, whatever medium their edges hold.

The current reads the material of its edge, and so do the update, the absorber and a load. Where one of them reads
another value than the update, the exchanged record differs. Each scene puts both points on edges that hold the
medium it is named after.
"""
import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation, Sphere
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import design_to_dict
from rfx.materials.lorentz import LorentzPole
from rfx.sources.sources import GaussianPulse
from tests._scene_changes import assert_same, run_pair, swap

MM = 1e-3
PULSE = GaussianPulse(f0=8e9, bandwidth=.8)
ON_THE_FACE = (((6 * MM, 4 * MM, 5 * MM), "ez"), ((9 * MM, 7 * MM, 4 * MM), "ey"))
GRADED = np.array([1., 1., .8, .7, .6, .6, .7, .8, 1., 1.]) * MM


def _scene(points=ON_THE_FACE, *, width=12 * MM, walls="pec", material=None, body=None, **mesh):
    height = float(sum(mesh.get("dz_profile", (10 * MM,))))
    sim = Simulation(freq_max=15e9, domain=(14 * MM, width, height), dx=MM, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x="cpml", y=walls, z="pec"), **mesh)
    if material is not None:
        sim.add_material("body", **material)
        sim.add(body or Box((0., 3.3 * MM, 0.), (14 * MM, 8.6 * MM, 5.2 * MM)), material="body")
    (source, driven), (probe, read) = points
    sim.add_source(source, driven, waveform=PULSE)
    sim.add_probe(probe, read)
    return sim


def _edge_voltage(sim):
    """The probe keeps the voltage of its edge: the current on a cut edge flows along the open part only."""
    document = design_to_dict(sim)
    document["observables"]["probes"][0]["edge_voltage"] = True
    return document


def _with(sim, declare):
    declare(sim)
    return sim


PLAIN = dict(eps_r=4.)
BESIDE_THE_WALL = (((6 * MM, 4 * MM, 5 * MM), "ez"), ((9 * MM, 11.5 * MM, 4 * MM), "ey"))
AT_THE_SPHERE = (((6 * MM, 4 * MM, 2 * MM), "ez"), ((9 * MM, 7.5 * MM, 5 * MM), "ey"))
SPHERE = Sphere((6 * MM, 6 * MM, 5 * MM), 2.7 * MM)
LOADED = (((6 * MM, 4 * MM, 5 * MM), "ez"), ((9 * MM, 7 * MM, 4 * MM), "ez"))
ON_THE_FILM = (((6 * MM, 4 * MM, 5 * MM), "ex"), ((9 * MM, 7 * MM, 5 * MM), "ey"))
CUT = Boundary("pec", "pec", conformal=True)
SCENES = {
    "dielectric": (lambda: _scene(material=PLAIN), {}),
    "lossy": (lambda: _scene(material=dict(eps_r=4., sigma=.05)), {}),
    "debye": (lambda: _scene(material=dict(eps_r=2., debye_poles=[DebyePole(3., 2e-11)])), {}),
    "lorentz": (lambda: _scene(material=dict(eps_r=2., lorentz_poles=[LorentzPole(6e10, 4e9, 4e21)])), {}),
    "smoothed": (lambda: _scene(material=dict(eps_r=4., sigma=.05)), dict(subpixel_smoothing=True)),
    "full tensor": (lambda: _scene(material=PLAIN), dict(subpixel_smoothing="full_tensor")),
    "graded": (lambda: _scene(material=dict(eps_r=4., sigma=.05), dz_profile=GRADED), {}),
    "graded, smoothed": (lambda: _scene(material=PLAIN, dz_profile=GRADED), dict(subpixel_smoothing=True)),
    "magnetic wall": (lambda: _scene(material=PLAIN, walls=Boundary("pec", "pmc")), {}),
    "cut wall": (lambda: _edge_voltage(_scene(BESIDE_THE_WALL, width=11.7 * MM, walls=CUT, material=PLAIN)), {}),
    "cut metal": (lambda: _with(_scene(AT_THE_SPHERE), lambda sim: sim.add(SPHERE, material="pec")),
                  dict(conformal_pec=True)),
    "smoothed metal": (lambda: _with(_scene(AT_THE_SPHERE), lambda sim: sim.add(SPHERE, material="pec")),
                       dict(subpixel_smoothing="kottke_pec")),
    "resistive film": (lambda: _with(_scene(ON_THE_FILM, material=PLAIN), lambda sim: sim.add_thin_conductor(
        Box((2 * MM, 2 * MM, 5 * MM), (12 * MM, 10 * MM, 5 * MM)), sigma_bulk=1e4, thickness=1e-6)), {}),
    "resistor": (lambda: _with(_scene(LOADED, material=PLAIN), lambda sim: sim.add_lumped_rlc(
        LOADED[1][0], "ez", R=80.)), {}),
    "series load": (lambda: _with(_scene(LOADED, material=PLAIN), lambda sim: sim.add_lumped_rlc(
        LOADED[1][0], "ez", R=20., L=1e-9, C=2e-13, topology="series")), {}),
    "inductor, full tensor": (lambda: _with(_scene(LOADED, material=PLAIN), lambda sim: sim.add_lumped_rlc(
        LOADED[1][0], "ez", L=1e-9)), dict(subpixel_smoothing="full_tensor")),
}


@pytest.mark.parametrize("name", SCENES)
def test_the_source_and_the_probe_can_be_exchanged(name):
    build, options = SCENES[name]
    assert_same(run_pair(build(), swap(0, 0), n_steps=500, compute_s_params=False, **options))
