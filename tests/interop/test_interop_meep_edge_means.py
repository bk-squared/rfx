"""Read the generated geometry on rfx's assembled Yee lattice, with and without Meep."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.pec import realized_pec_edge_masks
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import EPS_0, component_e_materials, component_h_materials
from rfx.geometry import Cylinder, OrientedBox, Sphere
from rfx.geometry.rasterize_grid import unpadded_high_walls
from rfx.grid import C0
from rfx.interop import UnsupportedDesignFeature, design_to_dict
from rfx.interop.emitters import emit_meep_script, plan_meep_projection
from rfx.materials.lorentz import drude_pole, lorentz_pole
from rfx.model.materials import pole_component_weights

MM = 1.e-3
BOARD = ("board", (0, 0, 0), (24, 16, 4))
STRIP = ("pec", (6, 6, 4), (18, 10, 6))
_TURNED = ((.8, -.6, 0.), (.6, .8, 0.), (0., 0., 1.))
POLES = [lorentz_pole(1.2, 2 * np.pi * 12e9, 2 * np.pi * .5e9),
         drude_pole(2 * np.pi * 3e9, 2 * np.pi * .3e9)]
MATERIALS = {
    "board": dict(eps_r=4.4), "top": dict(eps_r=2.2), "hole": dict(eps_r=1.),
    "lossy": dict(eps_r=3., sigma=.05), "magnetic": dict(eps_r=4.4, mu_r=2.),
    "kerr": dict(eps_r=1., chi3=1e-12), "nonlinear": dict(eps_r=4., chi3=2e-12),
    "dispersive": dict(eps_r=2., lorentz_poles=POLES),
}
SCENES = {
    "board": [BOARD],
    "metal in air": [("board", (0, 0, 0), (12, 16, 8)), ("pec", (16, 4, 2), (20, 10, 6))],
    "strip on a board": [BOARD, STRIP],
    "three dielectrics": [BOARD, ("top", (0, 0, 4), (12, 16, 6)), ("lossy", (6, 4, 2), (18, 10, 4))],
    "abutting": [("board", (0, 0, 0), (12, 16, 4)), ("board", (12, 0, 0), (24, 16, 4))],
    "overlap": [("board", (0, 0, 0), (24, 8, 4)), ("board", (0, 0, 0), (8, 16, 4))],
    "hole": [BOARD, ("hole", (8, 6, 0), (16, 12, 4))],
    "gap": [BOARD, ("top", (4, 4, 2), (10, 12, 6)), ("top", (11, 4, 2), (18, 12, 6))],
    "periodic slab": [("board", (0, 0, 2), (24, 16, 6))],
    "periodic seam": [("lossy", (-2, 4, 2), (4, 12, 6))],
    "lossy": [("lossy", (4, 4, 2), (18, 12, 6))],
    "magnetic": [("magnetic", (2, 2, 2), (22, 14, 4)), STRIP],
    "Kerr": [("kerr", (12, 4, 2), (24, 12, 6)), ("nonlinear", (0, 4, 2), (8, 12, 6))],
    "poles": [("dispersive", (4, 4, 2), (20, 12, 6))],
    "cylinder": [BOARD],
    "via": [("magnetic", (2, 2, 0), (22, 14, 4)), ("pec", (2, 2, 0), (22, 14, 2))],
    "curved": [("lossy", (2, 2, 0), (22, 14, 3))],
    "periodic magnetic seam": [("magnetic", (-2, 4, 2), (4, 12, 6))],
}


def _metres(point):
    return tuple(v * MM for v in point)


def _scene(name, dx=1.):
    periodic = name.startswith("periodic")
    boundary = BoundarySpec(x="periodic", y="periodic", z="cpml") if periodic else "cpml" if name == "Kerr" else "pec"
    sim = Simulation(freq_max=8e9, domain=_metres((24, 16, 8)), dx=dx * MM, boundary=boundary,
                     cpml_layers=8 if boundary != "pec" else 0,
                     snap="declared" if name in ("via", "curved") else "strict")
    boxes = SCENES[name]
    for material in sorted({b[0] for b in boxes} - {"pec"}):
        sim.add_material(material, **MATERIALS[material])
    for material, lo, hi in boxes:
        sim.add(Box(_metres(lo), _metres(hi)), material=material)
    if name == "cylinder":
        sim.add_material("top", **MATERIALS["top"])
        sim.add(Cylinder(center=_metres((12, 8, 5)), radius=3.4 * MM, height=2 * MM, axis="z"), material="top")
    if name == "via":
        sim.add(Cylinder(center=_metres((12, 8, 3)), radius=2.2 * MM, height=4 * MM, axis="z"), material="pec")
    if name == "curved":
        sim.add_material("top", **MATERIALS["top"])
        sim.add(OrientedBox(center=_metres((8, 8, 5)), size=_metres((6, 4, 2)), rotation=_TURNED), material="pec")
        sim.add(Sphere(center=_metres((17, 8, 4)), radius=2.7 * MM), material="top")
    height = 3.2 if name == "via" else .2
    sim.add_source(_metres((4, 6, height)), "ez", waveform=GaussianPulse(f0=4e9, bandwidth=.8), amplitude_kind="current")
    sim.add_probe(_metres((22, 12, height)), "ez")
    return sim


def _reference(sim):
    grid = sim._build_grid()
    periodic = sim._periodic_flags()
    walls = unpadded_high_walls(grid)
    cells, _, spec, mask, _, _, chi = sim._assemble_materials(grid)
    eps, sigma = component_e_materials(cells, periodic, high_wall=walls)
    mu = component_h_materials(cells, periodic, high_wall=walls)
    metal = realized_pec_edge_masks(mask, periodic=periodic) if mask is not None else (False,) * 3
    weights = [(p, pole_component_weights(m, periodic, high_wall=walls, field_dtype=cells.eps_r.dtype))
               for p, m in zip(*spec)] if spec else []
    for electric, components in ((True, "Ex Ey Ez"), (False, "Hx Hy Hz")):
        for axis, component in enumerate(components.split()):
            half = np.array([(a == axis) == electric for a in range(3)])
            lines = []
            for n, wrap, odd in zip(grid.shape, periodic, half):
                wall = electric and not wrap and not odd
                lines.append(np.arange(int(wall), n - int(not wrap and (odd or wall))))
            nodes = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1).reshape(-1, 3)
            points = (nodes + .5 * half - np.asarray(grid.axis_pads)) * float(grid.dx)

            def at(array):
                return np.broadcast_to(np.asarray(array), grid.shape)[tuple(nodes.T)]

            if electric:
                yield component, points, dict(eps=at(eps[axis]), sigma=at(sigma[axis]), metal=at(metal[axis]),
                                              chi=at(chi if chi is not None else 0.) * at(eps[axis]) / at(cells.eps_r),
                                              poles=[(p, at(w[axis])) for p, w in weights])
            else:
                yield component, points, dict(mu=at(mu[axis]), enclosed=_enclosed(metal, axis, nodes))


def _enclosed(metal, axis, nodes):
    """Where all four E edges around an H face are metal."""
    inside = np.ones(len(nodes), bool)
    for along in (a for a in range(3) if a != axis):
        across = 3 - axis - along
        for step in (0, 1):
            edge = nodes.copy()
            edge[:, across] += step
            cells = np.asarray(metal[along])
            inside &= cells[tuple((edge % cells.shape).T)] if cells.ndim else bool(cells)
    return inside


def _build(script, monkeypatch):
    """Capture the generated Python calls, including sizes, units, images and media."""
    def medium(epsilon=1., mu=1., D_conductivity=0., E_chi3=0., E_susceptibilities=()):
        return SimpleNamespace(eps=epsilon, mu=mu, loss=D_conductivity, chi=E_chi3, poles=E_susceptibilities, metal=False)

    def term(drude):
        return lambda frequency, gamma, sigma: (drude, frequency, gamma, sigma)

    mp = SimpleNamespace(Medium=medium, metal=SimpleNamespace(metal=True, mu=1.), Simulation=SimpleNamespace,
                         Vector3=lambda *v: np.array(v), Block=SimpleNamespace, Cylinder=SimpleNamespace,
                         Sphere=SimpleNamespace,
                         Source=lambda *args, **kwargs: None, CustomSource=SimpleNamespace, PML=SimpleNamespace,
                         LorentzianSusceptibility=term(False), DrudeSusceptibility=term(True))
    for token in "X Y Z Low High Ex Ey Ez Hx Hy Hz".split():
        setattr(mp, token, token)
    monkeypatch.setitem(sys.modules, "meep", mp)
    namespace = {"__name__": "generated"}
    exec(script, namespace)
    return namespace["build"](), namespace["UNIT_M"]


def _owners(geometry, points):
    owner = np.zeros(len(points), int)
    for index, obj in enumerate(geometry, 1):
        delta = points - obj.center
        if hasattr(obj, "radius") and not hasattr(obj, "height"):
            inside = np.linalg.norm(delta, axis=1) <= obj.radius
        elif hasattr(obj, "radius"):
            axis = np.argmax(obj.axis)
            radial = np.delete(delta, axis, axis=1)
            inside = (np.abs(delta[:, axis]) <= obj.height / 2) & (np.linalg.norm(radial, axis=1) <= obj.radius)
        else:
            if hasattr(obj, "e1"):
                delta = delta @ np.stack([obj.e1, obj.e2, obj.e3], axis=1)
            inside = (np.abs(delta) <= obj.size / 2).all(axis=1)
        owner[inside] = index
    return owner


@pytest.mark.parametrize("name", SCENES)
def test_script_paints_the_assembled_yee_materials(monkeypatch, name):
    sim = _scene(name)
    script = emit_meep_script(design_to_dict(sim), n_timesteps=1)
    built, unit = _build(script, monkeypatch)
    media = [SimpleNamespace(eps=1., mu=1., loss=0., chi=0., poles=(), metal=False),
             *(obj.material for obj in built.geometry)]
    for component, points, expected in _reference(sim):
        owners = _owners(built.geometry, points / unit)
        if name == "abutting":
            seam = np.isclose(points[:, 0], 12 * MM) & (points[:, 2] < 4 * MM)
            for index in np.unique(owners[seam]):
                assert index > 0
                obj = built.geometry[index - 1]
                delta = np.abs(points[seam & (owners == index)] / unit - obj.center)
                assert np.all(obj.size / 2 - delta >= .249 / built.resolution)
        if component.startswith("H"):
            open_face = ~expected["enclosed"]
            np.testing.assert_allclose(np.array([m.mu for m in media])[owners][open_face], expected["mu"][open_face],
                                       rtol=2e-6)
            continue
        np.testing.assert_array_equal(np.array([m.metal for m in media])[owners], expected["metal"])
        for index in np.unique(owners):
            m = media[index]
            if m.metal:
                continue
            mask = owners == index
            for key, value in (("eps", m.eps), ("sigma", m.loss * C0 * EPS_0 * m.eps / unit), ("chi", m.chi)):
                np.testing.assert_allclose(expected[key][mask], value, rtol=2e-6, atol=0.)
            assert len(m.poles) == sum(bool(w[mask].any()) for _, w in expected["poles"])
            for pole, weights in expected["poles"]:
                strength = 0.
                for drude, f, gamma, s in m.poles:
                    if drude == (pole.omega_0 == 0):
                        omega = 2 * np.pi * f * C0 / unit
                        if not drude:
                            assert omega == pytest.approx(pole.omega_0)
                        assert gamma * np.pi * C0 / unit == pytest.approx(pole.delta)
                        strength += s * omega**2
                np.testing.assert_allclose(weights[mask] * pole.kappa, strength, rtol=2e-6)
    if name == "periodic slab":
        assert np.all(built.geometry[0].size[:2] > built.cell_size[:2])
    assert built.eps_averaging is False
    assert built.ensure_periodicity is False


def test_board_surface_is_one_thin_block():
    sim = Simulation(freq_max=8e9, domain=_metres((200, 200, 8)), dx=MM, boundary="pec", cpml_layers=0)
    sim.add_material("board", eps_r=4.4)
    sim.add(Box((0., 0., 0.), _metres((200, 200, 6))), material="board")
    sim.add_source(_metres((10, 10, 4)), "ez", waveform=GaussianPulse(f0=4e9, bandwidth=.8), amplitude_kind="current")
    sim.add_probe(_metres((12, 10, 4)), "ez")
    plan = plan_meep_projection(design_to_dict(sim), n_timesteps=1)
    assert len(plan.geometry) < 20
    top = [o for o in plan.geometry if o.center[2] == pytest.approx(6.) and o.size[2] == pytest.approx(.5)]
    assert len(top) == 1 and min(top[0].size[:2]) >= 199.5


@pytest.mark.parametrize("material", ["nonlinear", "dispersive"])
def test_loss_and_a_dynamic_response_on_one_edge_refuse(material):
    sim = _scene("lossy")
    sim.add_material(material, **MATERIALS[material])
    sim.add(Box(_metres((18, 4, 2)), _metres((22, 12, 6))), material=material)
    with pytest.raises(UnsupportedDesignFeature, match=rf"{material}.*D_conductivity"):
        emit_meep_script(design_to_dict(sim))


_READ_YEE = """
import importlib.util
import sys

import meep as mp
import numpy as np

spec = importlib.util.spec_from_file_location("emitted", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
points = np.load(sys.argv[2])
sim = module.build()
sim.init_sim()
out = {}


def read(name, field, frequency=0.):
    axis = name[1]
    component = getattr(mp, field + axis)
    direction = getattr(mp, axis.upper())
    return np.array([sim.fields.get_chi1inv(component, direction, mp.vec(*point), frequency)
                     for point in points[name] / module.UNIT_M])


for name in points.files:
    out[name] = read(name, name[0])
    if name.startswith("E"):
        if sys.argv[4] == "poles":
            for f in (5e9, 9e9):
                out[name + str(f)] = read(name, "E", f * module.UNIT_M / module.C0)
        if sys.argv[4] in ("lossy", "three dielectrics", "periodic seam", "curved"):
            out["D" + name[1]] = read(name, "D", .01)

if sys.argv[4] == "Kerr":
    sim.reset_meep()
    sim = module.build()
    for obj in sim.geometry:
        obj.material = mp.Medium(epsilon=1. + obj.material.E_chi3_diag.x * 1.e12)
    sim.init_sim()
    for name in points.files:
        if name.startswith("E"):
            out[name + "chi"] = (1. / read(name, "E").real - 1.) * 1.e-12
np.savez(sys.argv[3], **out)
"""


@pytest.mark.slow
@pytest.mark.parametrize("dx", [1., 2. / 3.], ids=["1mm", "two-thirds-mm"])
@pytest.mark.parametrize("name", SCENES)
def test_meep_reads_the_assembled_yee_materials(tmp_path, name, dx):
    """Read E/H, D loss and pole response. Sample chi3 via a second epsilon-labelled geometry."""
    python = os.environ.get("RFX_MEEP_PYTHON")
    if python is None:
        pytest.importorskip("meep")
        python = sys.executable
    sim = _scene(name, dx)
    reference = list(_reference(sim))
    script, points, output = (tmp_path / f for f in ("emitted.py", "points.npz", "values.npz"))
    script.write_text(emit_meep_script(design_to_dict(sim), n_timesteps=1, unit_m=2 * MM))
    np.savez(points, **{component: xyz for component, xyz, _ in reference})
    done = subprocess.run([python, "-c", _READ_YEE, str(script), str(points), str(output), name],
                          capture_output=True, text=True, timeout=900, cwd=tmp_path)
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    with np.load(output) as data:
        for component, _, expected in reference:
            inverse = data[component]
            assert np.isfinite(inverse).all()
            if component.startswith("H"):
                open_face = ~expected["enclosed"]
                np.testing.assert_allclose(1 / inverse[open_face], expected["mu"][open_face], rtol=1e-4)
                continue
            free = ~expected["metal"]
            np.testing.assert_array_equal(np.abs(inverse) < 1e-12, ~free)
            np.testing.assert_allclose(1 / inverse[free], expected["eps"][free], rtol=1e-4)
            if name in ("lossy", "three dielectrics", "periodic seam", "curved"):
                loss = (1 / data["D" + component[1]]).imag * .01
                sigma = loss * C0 * EPS_0 * expected["eps"] / (2 * MM)
                np.testing.assert_allclose(sigma[free], expected["sigma"][free], rtol=1e-4, atol=1e-9)
            if name == "Kerr":
                np.testing.assert_allclose(data[component + "chi"][free], expected["chi"][free], rtol=1e-4, atol=1e-19)
            if name == "poles":
                for f in (5e9, 9e9):
                    w = 2 * np.pi * f
                    eps = expected["eps"].astype(complex)
                    for pole, weight in expected["poles"]:
                        eps += weight * pole.kappa / (pole.omega_0**2 - w**2 - 2j * pole.delta * w)
                    np.testing.assert_allclose(1 / data[component + str(f)][free], eps[free], rtol=1e-4)


def test_kerr_strength_on_a_surface_follows_the_solved_law():
    """On the low face of eps_r 4 in air, D = 2.5 E + chi3 (2.5 / 4) |E|^2 E solves rfx's update."""
    from rfx.stepping.kerr import apply_kerr_ade

    sim = _scene("Kerr")
    plan = plan_meep_projection(design_to_dict(sim), n_timesteps=1)
    face = next(m for m in plan.media if m.epsilon == 2.5 and m.e_chi3)
    chi3, eps, before, drive = 2e-12, 4., 3e5, 1e5
    zero = np.zeros((1, 1, 1))
    linear = SimpleNamespace(ex=zero, ey=zero, ez=zero + before + drive / face.epsilon)
    linear._replace = lambda **new: SimpleNamespace(**new)
    after = float(apply_kerr_ade(linear, (zero, zero, zero + before), zero + chi3, zero + eps).ez[0, 0, 0])
    inside = next(m for m in plan.media if m.epsilon == 4. and m.e_chi3)
    strength = face.e_chi3 / inside.e_chi3 * chi3

    def displacement(field):
        return face.epsilon * field + strength * field**3

    assert displacement(after) - displacement(before) == pytest.approx(drive, rel=1e-4)
