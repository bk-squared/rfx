"""#3633: subpixel smoothing refuses a dielectric shape with no signed distance.

Smoothing has no surface for such a body. Before #3633 its cell staircase
was written at each E component's own index, half a cell off on each
component along its two transverse axes, and the run gave no sign of it.
The staircase (smoothing off) still admits the same scene.
"""
import numpy as np
import pytest

from rfx import Simulation
from rfx.errors import RfxUnsupported
from rfx.geometry.via import Via

DX = 5e-4
N = 16
MODES = (True, "kottke_pec", "full_tensor")
MATCH = "no signed distance function"


def _via():
    return Via(center=(3.9e-3, 4.1e-3), drill_radius=1.3e-3, pad_radius=1.3e-3,
               layers=[(2.2e-3, 5.8e-3)])


def _mesh():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from rfx.geometry.mesh_import import MeshShape
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=2.1e-3)
    mesh.apply_translation((4.13e-3, 3.87e-3, 4.21e-3))
    return MeshShape(mesh)


SHAPES = {"mesh": _mesh, "via": _via}


def _sim(kind, graded):
    kw = dict(freq_max=20e9, dx=DX, boundary="cpml", cpml_layers=8)
    if graded:
        profile = np.full(N, DX)
        profile[3:5] = (DX * 0.9, DX * 1.1)
        kw.update({f"d{a}_profile": profile for a in "xyz"},
                  domain=(float(profile.sum()),) * 3)
    else:
        kw.update(domain=(N * DX,) * 3)
    sim = Simulation(**kw)
    sim.add_material("d25", eps_r=2.5)
    sim.add(SHAPES[kind](), material="d25")
    sim.add_source((1.6e-3, 1.8e-3, 2.1e-3), "ez")
    sim.add_probe((6.1e-3, 5.9e-3, 5.7e-3), "ez")
    return sim


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", sorted(SHAPES))
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_smoothing_refuses_dielectric_without_sdf(entry, kind, mode, graded):
    sim = _sim(kind, graded)
    graded_kottke = graded and mode == "kottke_pec"
    with pytest.raises((RfxUnsupported, NotImplementedError) if graded_kottke else RfxUnsupported) as refused:
        getattr(sim, entry)(n_steps=2, skip_preflight=True, subpixel_smoothing=mode)
    assert ("kottke_pec" if graded_kottke else MATCH) in str(refused.value)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("kind", sorted(SHAPES))
def test_staircase_admits_dielectric_without_sdf(kind, graded):
    result = _sim(kind, graded).run(n_steps=2, skip_preflight=True, subpixel_smoothing=False)
    assert np.all(np.isfinite(np.asarray(result.time_series)))


def test_staircase_with_preflight_admits_dielectric_without_sdf():
    """The refusal sits on the smoothing lanes only: preflight, which reads the
    smoothing pairs for pad continuation, admits the declaration with smoothing off."""
    result = _sim("mesh", False).run(n_steps=2, subpixel_smoothing=False)
    assert np.all(np.isfinite(np.asarray(result.time_series)))
