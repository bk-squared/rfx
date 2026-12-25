"""Contract tests for the rfx -> Meep script emitter.

*Solver-free tests* pin the projection against rfx's realized model (the unit,
the cell against the realized rfx grid, the PML spans, eps(w) of every mapped
material at three frequencies, the Block of the cells rfx realizes for a Box
and its pad continuation, the source and probe Yee entries rfx resolves, the
source current the emitted script computes against rfx's waveform at rfx's
step times, the monitor regions) and every refusal path, the designs rfx's
run() refuses as it builds the grid, prepares the solve and admits its
dispatch included, each also refused by run() itself, and the strip and wall
axis among them under snap='declared'.  They need no Meep.

*Five executed tests* (marked ``slow``) run emitted scripts under Meep.  One
compares the TM110 resonance read from the probe record of a vacuum PEC cavity
with the closed-form resonance of the same Yee lattice: the emitted grid,
walls and time step reproduce that lattice.  One reads the grid volume Meep
builds for a padded cell with odd pixel counts and checks it against rfx's
padded grid.  One runs the same cavity document in rfx and in Meep and
compares the probe's Ez record: the source current, its sample times, sign
and normalisation reproduce rfx's.  One does the same with an eps_r = 4 slab
whose face crosses the source edge, the witness of the header's [averaging]
claim on Box faces.  The last runs the flux and near-to-far code of an
open CPML domain and checks that it writes finite records of the declared
shape.  None shows that Meep and rfx agree where their absorbers differ, or
on lossy, dispersive or curved interfaces.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.yee import EPS_0
from rfx.errors import RfxRefusal
from rfx.geometry import Box, Cylinder, OrientedBox, Sphere
from rfx.grid import C0
from rfx.interop import UnsupportedDesignFeature, design_to_dict, simulation_from_design
from rfx.interop.emitters import MEEP_EMITTER_VERSION, emit_meep_script, plan_meep_projection
from rfx.interop.emitters.meep import FIELD_UNIT_V_PER_M
from rfx.interop.emitters.openems import PEC_SIGMA_THRESHOLD
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import drude_pole, lorentz_pole
from rfx.measurement import default_frequency_grid
from rfx.sources.sources import CWSource, GaussianPulse, ModulatedGaussian


_PULSE = GaussianPulse(f0=9.0e9, bandwidth=0.5)
_DOMAIN = (0.030, 0.020, 0.015)
_DX = 1.0e-3
_SOURCE = (0.011, 0.007, 0.005)
_PROBE = (0.019, 0.013, 0.008)


def _cavity(*, boundary="pec", cpml_layers=0, dx=_DX, domain=_DOMAIN, freq_max=12.0e9, snap="strict") -> Simulation:
    sim = Simulation(freq_max=freq_max, domain=domain, dx=dx, boundary=boundary, cpml_layers=cpml_layers, snap=snap)
    sim.add_source(_SOURCE, "ez", waveform=_PULSE, amplitude_kind="current")
    sim.add_probe(_PROBE, "ez")
    return sim


def _refuses(match: str):
    return pytest.raises(UnsupportedDesignFeature, match=match)


def _approximations(script: str) -> list[str]:
    for node in ast.parse(script).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "APPROXIMATIONS":
            return ast.literal_eval(node.value)
    raise AssertionError("the script defines no APPROXIMATIONS list")


@pytest.mark.parametrize("dx, unit_m, resolution", [
    (0.5e-3, 1.0e-3, 2),
    (1.0e-3 / 3.0, 1.0e-3, 3),
    (1.0e-3, 1.0e-3, 1),
    (0.3e-3, 0.3e-3, 1),
])
def test_unit_is_a_whole_number_of_cells(dx, unit_m, resolution):
    plan = plan_meep_projection(design_to_dict(_cavity(dx=dx, domain=(0.030, 0.021, 0.015))))
    assert plan.resolution == resolution
    assert plan.unit_m == pytest.approx(unit_m, rel=1e-12)
    assert plan.unit_m / plan.resolution == pytest.approx(dx, rel=1e-12)


def test_unit_passed_in_must_hold_whole_cells():
    doc = design_to_dict(_cavity())
    assert plan_meep_projection(doc, unit_m=2.0e-3).resolution == 2
    with _refuses("unit_m=0.0015"):
        plan_meep_projection(doc, unit_m=1.5e-3)


@pytest.mark.parametrize("cpml_layers, boundary", [
    (0, "pec"),
    (8, "cpml"),
    (10, BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml"))),
    (12, BoundarySpec(x=Boundary(lo="cpml", hi="cpml", lo_thickness=6), y="cpml", z="cpml")),
])
def test_meep_cell_is_the_realized_rfx_grid(cpml_layers, boundary):
    sim = _cavity(boundary=boundary, cpml_layers=cpml_layers)
    plan = plan_meep_projection(design_to_dict(sim))
    grid = sim._build_grid()
    assert tuple(p + 1 for p in plan.cell_pixels) == tuple(grid.shape)
    assert plan.dt_s == pytest.approx(float(grid.dt), rel=1e-12)
    pml = {(axis, side): thickness for axis, side, thickness in plan.pml}
    for axis in "xyz":
        for side in ("lo", "hi"):
            pad = int(getattr(grid, f"pad_{axis}_{side}"))
            if pad:
                assert pml[(axis, side)] == pytest.approx(pad / plan.resolution, rel=1e-12)
            else:
                assert (axis, side) not in pml


def test_lo_thickness_sets_its_own_pml_span():
    sim = _cavity(boundary=BoundarySpec(x=Boundary(lo="cpml", hi="cpml", lo_thickness=6), y="cpml", z="cpml"),
                  cpml_layers=12)
    plan = plan_meep_projection(design_to_dict(sim))
    pml = {(axis, side): thickness for axis, side, thickness in plan.pml}
    assert (plan.pad_lo[0], plan.pad_hi[0]) == (6, 12)
    assert pml[("x", "lo")] == pytest.approx(6.0) and pml[("x", "hi")] == pytest.approx(12.0)


def test_pec_cavity_has_no_pml_and_no_k_point():
    plan = plan_meep_projection(design_to_dict(_cavity()))
    assert plan.pml == () and plan.k_point is None
    assert plan.cell_pixels == (30, 20, 15)


def test_periodic_axes_become_a_zero_k_point():
    sim = _cavity(boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"), cpml_layers=8)
    plan = plan_meep_projection(design_to_dict(sim))
    grid = sim._build_grid()
    assert plan.k_point == (0.0, 0.0, 0.0)
    assert plan.periodic_axes == "xy"
    assert (plan.cell_pixels[0], plan.cell_pixels[1], plan.cell_pixels[2] + 1) == tuple(grid.shape)
    assert {(axis, side) for axis, side, _ in plan.pml} == {("z", "lo"), ("z", "hi")}


def test_periodic_beside_a_pec_wall_refuses():
    sim = _cavity(boundary=BoundarySpec(x="periodic", y="periodic", z="pec"), cpml_layers=0)
    with _refuses("beside the periodic axes"):
        plan_meep_projection(design_to_dict(sim))


def test_pmc_and_conformal_faces_refuse():
    sim = _cavity(boundary=BoundarySpec(x="cpml", y=Boundary(lo="pmc", hi="cpml"), z="cpml"), cpml_layers=8)
    with _refuses("pmc face y_lo"):
        plan_meep_projection(design_to_dict(sim))
    doc = design_to_dict(_cavity())
    doc["boundary"]["spec"]["x"]["conformal"] = True
    with _refuses("conformal"):
        plan_meep_projection(doc)


def _meep_eps(medium, freq_meep: float) -> complex:
    """Meep's documented eps(w), convention e^{-iwt}, frequencies in c/a."""
    w = 2.0 * math.pi * freq_meep
    eps = complex(medium.epsilon)
    for kind, frequency, gamma, sigma in medium.susceptibilities:
        wn, gn = 2.0 * math.pi * frequency, 2.0 * math.pi * gamma
        if kind == "lorentzian":
            eps += sigma * wn ** 2 / (wn ** 2 - w ** 2 - 1j * w * gn)
        else:
            eps += -sigma * wn ** 2 / (w * (w + 1j * gn))
    return (1.0 + 1j * medium.d_conductivity / w) * eps


def _rfx_eps(eps_inf: float, sigma: float, poles, omega: float) -> complex:
    """rfx's eps(w), convention e^{+jwt}: eps_inf + sum kappa/(w0^2 - w^2 + 2j delta w) - j sigma/(w eps0)."""
    eps = complex(eps_inf)
    for pole in poles:
        eps += pole.kappa / (pole.omega_0 ** 2 - omega ** 2 + 2j * pole.delta * omega)
    return eps - 1j * sigma / (omega * EPS_0)


_LORENTZ = lorentz_pole(3.0, 2.0 * math.pi * 8.0e9, 2.0 * math.pi * 0.4e9)
_DRUDE = drude_pole(2.0 * math.pi * 20.0e9, 2.0 * math.pi * 1.5e9)
_MATERIALS = {
    "lossy": dict(eps_r=4.4, sigma=0.02),
    "lorentz": dict(eps_r=2.0, lorentz_poles=[_LORENTZ]),
    "drude": dict(eps_r=1.0, lorentz_poles=[_DRUDE]),
    "both": dict(eps_r=1.5, mu_r=2.0, lorentz_poles=[_LORENTZ, _DRUDE]),
}


def _painted(materials: dict) -> Simulation:
    sim = _cavity()
    for n, (name, kwargs) in enumerate(materials.items()):
        sim.add_material(name, **kwargs)
        sim.add(Box((0.003 + 0.006 * n, 0.003, 0.003), (0.006 + 0.006 * n, 0.006, 0.006)), material=name)
    return sim


@pytest.mark.parametrize("name", sorted(_MATERIALS))
@pytest.mark.parametrize("freq_hz", [2.0e9, 7.5e9, 11.0e9])
def test_material_eps_is_rfx_eps_conjugated(name, freq_hz):
    plan = plan_meep_projection(design_to_dict(_painted(_MATERIALS)))
    medium = {m.name: m for m in plan.media}[name]
    spec = _MATERIALS[name]
    rfx = _rfx_eps(spec["eps_r"], spec.get("sigma", 0.0), spec.get("lorentz_poles", []), 2.0 * math.pi * freq_hz)
    meep = _meep_eps(medium, freq_hz * plan.unit_m / C0)
    assert meep == pytest.approx(rfx.conjugate(), rel=1e-12)
    assert medium.mu == spec.get("mu_r", 1.0)


def test_cell_courant_limit_refuses_before_export():
    with _refuses("cell Courant limit"):
        emit_meep_script(design_to_dict(_painted({"fast": dict(eps_r=.5)})))


def test_kerr_in_upml_refuses_before_export():
    sim = _cavity(boundary="upml", cpml_layers=8)
    sim.add_material("kerr", eps_r=1., chi3=1.e-12)
    sim.add(Box((.020, .004, .003), (.030, .008, .007)), material="kerr")
    with _refuses("UPML absorber"):
        emit_meep_script(design_to_dict(sim))


def test_chi3_maps_to_e_chi3():
    assert "E_chi3=1e-18" in emit_meep_script(design_to_dict(_painted({"kerr": dict(eps_r=2.0, chi3=1.0e-18)})))


@pytest.mark.parametrize("kwargs, match", [
    (dict(eps_r=2.0, debye_poles=[DebyePole(delta_eps=2.0, tau=1.0e-11)]), "Debye"),
    (dict(eps_r=2.0, sigma=0.1, lorentz_poles=[_LORENTZ]), "poles or chi3"),
    (dict(eps_r=2.0, sigma=0.1, chi3=1.0e-18), "poles or chi3"),
    (dict(sigma=5.8e7, chi3=1e-20), "chi3"),
    (dict(sigma=5.8e7, debye_poles=[DebyePole(delta_eps=1., tau=1e-11)]), "Debye"),
    (dict(sigma=5.8e7, lorentz_poles=[_LORENTZ]), "Lorentz"),
    (dict(sigma=5.8e7, lorentz_poles=[_DRUDE]), "Lorentz|Drude"),
])
def test_inexact_materials_refuse(kwargs, match):
    with _refuses(match):
        plan_meep_projection(design_to_dict(_painted({"m": kwargs})))


@pytest.mark.parametrize("sigma, metal", [
    (0.999 * PEC_SIGMA_THRESHOLD, False),
    (PEC_SIGMA_THRESHOLD, True),
    (1.0e10, True),
])
def test_pec_threshold(sigma, metal):
    plan = plan_meep_projection(design_to_dict(_painted({"c": dict(sigma=sigma)})))
    assert plan.media[0].is_metal is metal


def test_paint_order_puts_every_metal_last():
    sim = _cavity()
    sim.add_material("diel", eps_r=3.0)
    sim.add(Box((0.002, 0.002, 0.002), (0.010, 0.010, 0.010)), material="diel")
    sim.add(Box((0.004, 0.004, 0.004), (0.008, 0.008, 0.008)), material="pec")
    sim.add(Box((0.005, 0.005, 0.005), (0.012, 0.012, 0.012)), material="diel")
    plan = plan_meep_projection(design_to_dict(sim))
    assert [o.index for o in plan.objects] == [0, 2, 1]
    assert [o.is_metal for o in plan.objects] == [False, False, True]
    script = emit_meep_script(design_to_dict(sim))
    assert script.rindex("material=media['mat_diel']") < script.index("material=media['metal_pec']")


def test_shapes_map_to_meep_primitives():
    sim = _cavity()
    sim.add_material("diel", eps_r=2.0)
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    rotation = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    sim.add(OrientedBox(center=(0.015, 0.010, 0.007), size=(0.006, 0.004, 0.002), rotation=rotation), material="diel")
    sim.add(Cylinder(center=(0.010, 0.010, 0.007), radius=0.002, height=0.004, axis="x"), material="diel")
    sim.add(Sphere(center=(0.020, 0.010, 0.007), radius=0.003), material="diel")
    plan = plan_meep_projection(design_to_dict(sim))
    oriented, cylinder, sphere = plan.objects
    assert oriented.kind == "block" and oriented.size == pytest.approx((6.0, 4.0, 2.0))
    assert oriented.axes[0] == pytest.approx((c, s, 0.0)) and oriented.axes[1] == pytest.approx((-s, c, 0.0))
    assert cylinder.kind == "cylinder" and cylinder.axes == ((1.0, 0.0, 0.0),)
    assert (cylinder.radius, cylinder.height) == pytest.approx((2.0, 4.0))
    assert sphere.kind == "sphere" and sphere.radius == pytest.approx(3.0)
    assert sphere.center == pytest.approx((20.0, 10.0, 7.0))
    script = emit_meep_script(design_to_dict(sim))
    for primitive in ("mp.Block(", "e1=mp.Vector3(", "mp.Cylinder(", "mp.Sphere("):
        assert primitive in script


def test_boxes_touching_an_absorbing_face_continue_through_the_pad():
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_material("diel", eps_r=2.0)
    sim.add(Box((0.0, 0.008, 0.004), (0.010, 0.012, 0.006)), material="diel")
    sim.add(Box((0.020, 0.008, 0.004), (0.030, 0.012, 0.006)), material="pec")
    plan = plan_meep_projection(design_to_dict(sim))
    diel, metal = plan.objects
    assert diel.continued == ("x_lo",) and metal.continued == ("x_hi",)
    assert diel.center[0] - diel.size[0] / 2.0 == pytest.approx(-8.0)
    assert metal.center[0] + metal.size[0] / 2.0 == pytest.approx(38.0)


def _box_doc(lo, hi, material: str, *, boundary="cpml", cpml_layers=8, snap="strict") -> dict:
    """A cavity document holding one Box with the given corners, set in the document so faces may lie off nodes."""
    sim = _cavity(boundary=boundary, cpml_layers=cpml_layers, snap=snap)
    if material != "pec":
        sim.add_material(material, eps_r=2.0)
    sim.add(Box((0.010, 0.008, 0.004), (0.012, 0.012, 0.006)), material=material)
    doc = design_to_dict(sim)
    doc["geometry"][0]["shape"]["params"]["corner_lo"] = list(lo)
    doc["geometry"][0]["shape"]["params"]["corner_hi"] = list(hi)
    return doc


def _span(block, axis: int) -> tuple[float, float]:
    return block.center[axis] - block.size[axis] / 2.0, block.center[axis] + block.size[axis] / 2.0


@pytest.mark.parametrize("material, snap, x_lo, x_hi, block_x, continued", [
    ("diel", "strict", 0.010, 0.0293, (10.0, 29.0), ()),
    ("diel", "strict", 0.010, 0.0297, (10.0, 38.0), ("x_hi",)),
    ("diel", "strict", 0.0003, 0.010, (-8.0, 10.0), ("x_lo",)),
    ("pec", "declared", 0.010, 0.0293, (10.0, 29.0), ()),
    ("pec", "declared", 0.010, 0.0297, (10.0, 38.0), ("x_hi",)),
])
def test_box_is_the_block_of_the_cells_rfx_realizes(material, snap, x_lo, x_hi, block_x, continued):
    """30 cells on x, 8 CPML layers: a hi face at 29.3 cells leaves cell 29 out, at 29.7 takes it and continues.

    A lo face at 0.3 cells takes cell 0 and continues through x_lo.  Each
    moved face is itemised under [box faces], and a continuation under
    [pad continuation] only when one happens.  The PEC rows miss the declared
    x extent by -1.55 % and +1.52 %, which rfx's run() refuses under
    snap='strict' (the strip row of the refusal table below is the same
    refusal), so they run under snap='declared'.
    """
    plan = plan_meep_projection(_box_doc((x_lo, 0.008, 0.004), (x_hi, 0.012, 0.006), material, snap=snap))
    (block,) = plan.objects
    assert _span(block, 0) == pytest.approx(block_x)
    assert _span(block, 1) == pytest.approx((8.0, 12.0)) and _span(block, 2) == pytest.approx((4.0, 6.0))
    assert block.continued == continued
    notes = {note.split("]")[0] + "]": note for note in plan.approximations if note.startswith("[")}
    assert "geometry[0] x_" in notes["[box faces]"]
    assert ("[pad continuation]" in notes) == bool(continued)


def test_box_painting_pad_cells_rfx_fills_with_vacuum_refuses():
    """A Box in the x_lo pad that misses cell 0: rfx's pad copies cell 0 over it, and no Block paints that."""
    with _refuses("Blocks in the absorber pad of x_lo"):
        plan_meep_projection(_box_doc((-0.005, 0.008, 0.004), (0.0004, 0.012, 0.006), "diel"))
    with _refuses("Blocks in the absorber pad of x_lo"):
        plan_meep_projection(_box_doc((-0.006, 0.008, 0.004), (-0.002, 0.012, 0.006), "diel"))


def test_pole_box_through_an_absorbing_face_refuses():
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_material("disp", eps_r=2.0, lorentz_poles=[_LORENTZ])
    sim.add(Box((0.0, 0.008, 0.004), (0.010, 0.012, 0.006)), material="disp")
    with _refuses("Blocks in the absorber pad of x_lo"):
        plan_meep_projection(design_to_dict(sim))


def test_other_shapes_near_an_absorber_refuse():
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_material("diel", eps_r=2.0)
    sim.add(Sphere(center=(0.0015, 0.010, 0.007), radius=0.001), material="diel")
    with _refuses("near the absorbing face x_lo"):
        plan_meep_projection(design_to_dict(sim))


@pytest.mark.parametrize("material, x_lo, x_hi, match", [
    ("diel", 0.0106, 0.0109, "ZERO cells"),
    ("pec", 0.0102, 0.0108, "thinner than one cell"),
])
def test_boxes_rfx_refuses_are_refused_with_its_reason(material, x_lo, x_hi, match):
    with _refuses(match):
        plan_meep_projection(_box_doc((x_lo, 0.008, 0.004), (x_hi, 0.012, 0.006), material, boundary="pec",
                                      cpml_layers=0))


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_full_span_substrate_ground_and_strip_project_in_any_paint_order(order):
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_material("substrate", eps_r=4.4, sigma=0.002)
    sim.add_material("strip", eps_r=2.2)
    entries = [(Box((0.0, 0.0, 0.002), (0.030, 0.020, 0.004)), "substrate"),
               (Box((0.0, 0.0, 0.001), (0.030, 0.020, 0.002)), "pec"),
               (Box((0.0, 0.008, 0.003), (0.030, 0.012, 0.005)), "strip")]
    for k in order:
        sim.add(entries[k][0], material=entries[k][1])
    plan = plan_meep_projection(design_to_dict(sim))
    spans = {o.ident: tuple(v for axis in range(3) for v in _span(o, axis)) for o in plan.objects}
    assert spans["mat_substrate"] == pytest.approx((-8.0, 38.0, -8.0, 28.0, 2.0, 4.0))
    assert spans["metal_pec"] == pytest.approx((-8.0, 38.0, -8.0, 28.0, 1.0, 2.0))
    assert spans["mat_strip"] == pytest.approx((-8.0, 38.0, 8.0, 12.0, 3.0, 5.0))


def test_box_across_a_periodic_face_is_the_run_of_cells_its_images_fill():
    periodic = BoundarySpec(x="periodic", y="periodic", z="cpml")
    doc = _box_doc((-0.003, 0.008, 0.004), (0.005, 0.012, 0.006), "diel", boundary=periodic)
    (block,) = plan_meep_projection(doc).objects
    assert _span(block, 0) == pytest.approx((27.0, 35.0))
    sim = _cavity(boundary=periodic, cpml_layers=8)
    sim.add_material("diel", eps_r=2.0)
    sim.add(Sphere(center=(0.001, 0.010, 0.007), radius=0.002), material="diel")
    with _refuses("crossing the periodic face x_lo"):
        plan_meep_projection(design_to_dict(sim))


def test_zero_thickness_box_refuses():
    sim = _cavity()
    sim.add(Box((0.010, 0.005, 0.007), (0.020, 0.015, 0.007)), material="pec")
    with _refuses("zero-thickness box"):
        plan_meep_projection(design_to_dict(sim))


def test_source_carries_the_rfx_waveform_and_its_yee_point():
    plan = plan_meep_projection(design_to_dict(_cavity()))
    (source,) = plan.sources
    assert source.kind == "gaussian_pulse"
    assert dict(source.params) == {"f0": 9.0e9, "bandwidth": 0.5, "amplitude": 1.0, "cutoff": 3.0}
    assert source.center == pytest.approx((11.0, 7.0, 5.5))
    (probe,) = plan.probes
    assert probe.point == pytest.approx((19.0, 13.0, 8.5))


def test_h_probe_sits_on_its_yee_face_and_snaps_are_itemised():
    sim = _cavity()
    sim.add_probe((0.0192, 0.013, 0.008), "hx")
    plan = plan_meep_projection(design_to_dict(sim))
    assert plan.probes[1].point == pytest.approx((19.0, 13.5, 8.5))
    assert any("snapped to the rfx node" in note for note in plan.approximations)


def test_points_take_the_yee_entry_rfx_field_index_resolves():
    """An Ez probe on the top PEC wall node moves one edge inward; an Ez probe at x = L wraps to x = 0."""
    sim = _cavity()
    sim.add_probe((0.019, 0.013, 0.015), "ez")
    plan = plan_meep_projection(design_to_dict(sim))
    assert plan.probes[1].point == pytest.approx((19.0, 13.0, 14.5))
    assert any(note.startswith("observables.probes[1] snapped") for note in plan.approximations)
    sim = _cavity(boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"), cpml_layers=8)
    sim.add_probe((0.030, 0.013, 0.008), "ez")
    assert plan_meep_projection(design_to_dict(sim)).probes[1].point == pytest.approx((0.0, 13.0, 8.5))
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_probe((-0.003, 0.013, 0.008), "ez", allow_in_absorber=True)
    assert plan_meep_projection(design_to_dict(sim)).probes[1].point == pytest.approx((-3.0, 13.0, 8.5))


def _ntff_on_periodic_axes() -> dict:
    doc = design_to_dict(_cavity(boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"), cpml_layers=8))
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_ntff_box((0.005, 0.005, 0.004), (0.025, 0.015, 0.011), freqs=[9.0e9])
    doc["observables"]["ntff"] = design_to_dict(sim)["observables"]["ntff"]
    return doc


def _relative_strength_pole() -> dict:
    doc = design_to_dict(_painted({"lorentz": _MATERIALS["lorentz"]}))
    records = doc["materials"] if "lorentz" in doc["materials"] else doc["material_library"]
    records["lorentz"]["lorentz_poles"][0]["kappa"] = {"kind": "relative_strength", "value": 1.0}
    return doc


def _mutated(mutate, *, boundary="pec", cpml_layers=0) -> dict:
    doc = design_to_dict(_cavity(boundary=boundary, cpml_layers=cpml_layers))
    mutate(doc)
    return doc


@pytest.mark.parametrize("build, match", [
    (_ntff_on_periodic_axes, "with periodic axes"),
    (_relative_strength_pole, "RelativeStrength"),
    (lambda: _mutated(lambda d: d["solver"].__setitem__("dt_min_cell", 1.0e-4)), "dt_min_cell=0.0001"),
    (lambda: _mutated(lambda d: d["boundary"]["spec"]["x"].__setitem__("lo_thickness", 0), boundary="cpml",
                      cpml_layers=8), "absorbing face x_lo with 0 layers"),
    (lambda: _mutated(lambda d: d["excitations"]["soft_sources"][0].__setitem__("position", [0.040, 0.007, 0.005])),
     "outside the grid"),
    (lambda: _mutated(lambda d: d["observables"]["probes"][0].__setitem__("position", [0.040, 0.013, 0.008])),
     "outside the grid"),
    (lambda: _mutated(lambda d: d["observables"]["probes"][0].__setitem__("position", [-0.003, 0.013, 0.008]),
                      boundary="cpml", cpml_layers=8), "into the x-lo CPML pad"),
    (lambda: _mutated(lambda d: d["excitations"]["soft_sources"][0].__setitem__("component", "hz")),
     "component 'hz'"),
])
def test_constructs_without_a_meep_counterpart_refuse(build, match):
    with _refuses(match):
        plan_meep_projection(build())


_ORIENTED = OrientedBox(center=(0.015, 0.010, 0.007), size=(0.006, 0.004, 0.002),
                        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
_CYLINDER = Cylinder(center=(0.010, 0.010, 0.007), radius=0.002, height=0.004, axis="x")
_SPHERE = Sphere(center=(0.020, 0.010, 0.007), radius=0.003)


def _painted_doc(materials: dict, mutate) -> dict:
    """The painted cavity's document, changed by ``mutate(document, record of the first material)``."""
    doc = design_to_dict(_painted(materials))
    name = next(iter(materials))
    mutate(doc, (doc["materials"] if name in doc["materials"] else doc["material_library"])[name])
    return doc


def _one_shape(shape, material: str = "diel", **params) -> dict:
    """The cavity's document holding *shape* in *material*, its document params then set from *params*."""
    sim = _cavity()
    sim.add_material("diel", eps_r=2.0)
    sim.add(shape, material=material)
    doc = design_to_dict(sim)
    doc["geometry"][0]["shape"]["params"].update(params)
    return doc


def _observed(mutate) -> dict:
    """An open cavity with the flux plane 'plane' and an NTFF box, its observables section changed by *mutate*."""
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_flux_monitor(axis="x", coordinate=0.015, freqs=np.array([9.0e9]), size=(0.010, 0.006),
                         center=(0.010, 0.008), name="plane")
    sim.add_ntff_box((0.005, 0.005, 0.004), (0.025, 0.015, 0.011), freqs=[9.0e9])
    doc = design_to_dict(sim)
    mutate(doc["observables"])
    return doc


@pytest.mark.parametrize("build, match", [
    (lambda: _mutated(lambda d: d.__setitem__("mesh", [])),
     "mesh: expected a mapping in the design document, got list"),
    (lambda: _mutated(lambda d: d["domain"].pop("mode")), r"domain: missing keys \['mode'\]"),
    (lambda: _mutated(lambda d: d.__setitem__("thin_conductors", {})),
     "thin_conductors: expected a list in the design document, got dict"),
    (lambda: _mutated(lambda d: d["domain"].__setitem__("freq_max", math.nan)), "expected a finite number, got nan"),
    (lambda: _mutated(lambda d: d["boundary"]["spec"]["x"].__setitem__("lo", "mur")),
     "boundary token 'mur' on face x_lo"),
    (lambda: _mutated(lambda d: d["boundary"]["spec"]["x"].__setitem__("lo", "periodic")),
     r"boundary\.spec\.x with one periodic face"),
    (lambda: _mutated(lambda d: d["boundary"]["legacy"].__setitem__("periodic_axes", "x")),
     r"boundary\.legacy\.periodic_axes='x'"),
    (lambda: _mutated(lambda d: d["boundary"]["legacy"].__setitem__("pec_faces", ["x_lo"]), boundary="cpml",
                      cpml_layers=8), r"boundary\.legacy\.pec_faces=\['x_lo'\]"),
    (lambda: _mutated(lambda d: d["boundary"]["legacy"].__setitem__("boundary", 1)), "expected a token string"),
    (lambda: _painted_doc({"m": dict(eps_r=2.0)},
                          lambda d, r: [section.update(m=r) for section in (d["materials"], d["material_library"])]),
     "in both 'materials' and 'material_library'"),
    (lambda: _painted_doc({"m": dict(eps_r=2.0)}, lambda d, r: d["geometry"][0].__setitem__("material_name", "x")),
     "in neither 'materials' nor 'material_library'"),
    (lambda: _painted_doc({"m": dict(eps_r=2.0)}, lambda d, r: r.__setitem__("eps_r", -1.0)), "eps_r=-1.0"),
    (lambda: _painted_doc({"m": dict(eps_r=2.0)}, lambda d, r: r.__setitem__("mu_r", 0.0)), "mu_r=0.0"),
    (lambda: _painted_doc({"lorentz": _MATERIALS["lorentz"]},
                          lambda d, r: r["lorentz_poles"][0].__setitem__("omega_0", -1.0)), "omega_0=-1.0"),
    (lambda: _painted_doc({"drude": _MATERIALS["drude"]},
                          lambda d, r: r["lorentz_poles"][0].__setitem__("kappa", 0.0)), "kappa=0.0"),
    (lambda: _one_shape(_ORIENTED, size=[0.006, 0.0, 0.002]), "with a zero or negative size"),
    (lambda: _one_shape(_CYLINDER, radius=0.0), "with a zero or negative size"),
    (lambda: _one_shape(_SPHERE, radius=0.0), "with a zero or negative size"),
    (lambda: _one_shape(_CYLINDER, axis="w"), "the cylinder axis must be one of x, y, z"),
    (lambda: _one_shape(_ORIENTED, rotation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), "expected a 3x3 matrix"),
    (lambda: _painted_doc({"m": dict(eps_r=2.0)}, lambda d, r: d["geometry"][0].__setitem__("material_name", 5)),
     r"geometry\[0\]\.material_name=5"),
    (lambda: _mutated(lambda d: d["domain"]["extent"].__setitem__(0, 0.0305),
                      boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"), cpml_layers=8),
     "Periodic grid requires a common dx dividing each L"),
    (lambda: _mutated(lambda d: d["mesh"].__setitem__("dx", -1.0e-3)), "the mesh step must be positive"),
    (lambda: _mutated(lambda d: d["solver"].__setitem__("adi_cfl_factor", 0.5)), "solver='yee'"),
    (lambda: _mutated(lambda d: d["observables"]["probes"][0].__setitem__("component", "jz")),
     "a point probe records one of ex, ey, ez, hx, hy, hz"),
    (lambda: _observed(lambda o: o["flux_monitors"][0].__setitem__("axis", "w")), "axis 'w'"),
    (lambda: _observed(lambda o: o["flux_monitors"][0].__setitem__("size", [0.0, 0.006])),
     "the window resolves to no interior cell"),
    (lambda: _observed(lambda o: o["ntff"]["corner_hi"].__setitem__(2, 0.004)), "the box snaps to zero thickness"),
    (lambda: _box_doc((0.0302, 0.008, 0.004), (0.0308, 0.012, 0.006), "diel", boundary="pec", cpml_layers=0),
     "only in the node-provider cell past the outer x_hi wall"),
])
def test_documents_the_reader_or_the_planner_refuses(build, match):
    """Each mutation reaches one refusal of the emitter, which names the construct and the reason."""
    with _refuses(match):
        plan_meep_projection(build())


def test_two_flux_monitors_of_one_name_refuse():
    """The script keys its flux records by monitor name, so the second record would overwrite the first."""
    doc = _observed(lambda o: o["flux_monitors"].append(copy.deepcopy(o["flux_monitors"][0])))
    with _refuses(r"observables\.flux_monitors\[1\] name 'plane'"):
        plan_meep_projection(doc)


def _source_on_a_pec_box_edge() -> dict:
    """The cavity's Ez source on the edge line x = 11 mm, y = 7 mm of a PEC Box."""
    sim = _cavity()
    sim.add(Box((0.011, 0.004, 0.003), (0.016, 0.007, 0.008)), material="pec")
    return design_to_dict(sim)


_WALL_OFF_THE_CELLS = (0.0306, 0.020, 0.015)


def _strip_off_the_nodes(snap: str = "strict") -> Simulation:
    """rfx's narrowed PEC strip on the cavity's 1 mm grid: y from 3.9 to 6.1 mm realizes 4 to 6 mm, -9.09 %."""
    sim = _cavity(snap=snap)
    sim.add(Box((0.002, 0.0039, 0.004), (0.008, 0.0061, 0.005)), material="pec")
    return sim


def _ntff_in_the_pec_cavity() -> dict:
    sim = _cavity()
    sim.add_ntff_box((0.005, 0.005, 0.004), (0.025, 0.015, 0.011), freqs=[9.0e9])
    return design_to_dict(sim)


_RFX_RUN_REFUSALS = [
    (lambda: design_to_dict(_strip_off_the_nodes()), r"y extent miss -0\.2 cells \(-9\.09090909091 %\)"),
    (lambda: design_to_dict(_cavity(domain=_WALL_OFF_THE_CELLS)), r"wall axis 'x': declared 30\.6 mm, solved 31"),
    (lambda: _one_shape(Sphere(center=(0.020, 0.010, 0.007), radius=0.3 * _DX)),
     r"Material volume 'diel' \(Sphere\) is smaller than one cell can hold at every position"),
    (lambda: _one_shape(Cylinder(center=(0.020, 0.010, 0.007), radius=0.3 * _DX, height=0.004, axis="z"),
                        material="pec"), "PEC Cylinder 'pec' is thinner than one cell"),
    (lambda: _mutated(lambda d: d["excitations"]["soft_sources"][0].update(component="ex",
                                                                           position=[0.011, 0.007, 0.0])),
     r"is dead: its own E edge is PEC\. Declared PEC wall face\(s\): z_lo\."),
    (_source_on_a_pec_box_edge,
     r"is dead: its own E edge is PEC\. Realized conductor provenance \(assembly\): geometry\[0\]\."),
    (_ntff_in_the_pec_cavity,
     r"run dispatch: an NTFF box radiates its surface currents into free space, but .* is pec"),
]


@pytest.mark.parametrize("build, match", _RFX_RUN_REFUSALS)
def test_designs_rfx_run_refuses_are_refused_with_its_reason(build, match):
    """rfx's grid build, solve preparation and dispatch, as run() does them, refuse what Meep would still run.

    Under the default snap='strict': a PEC strip whose y extent realizes
    -9.09 % of the declared one meets the realization verdict of
    ``solve_conductors``; a PEC-wall x axis declared 30.6 mm and solved as
    31 cells meets ``judge_wall_axes`` in ``sim._build_grid()``.  A dielectric
    Sphere of radius 0.3 dx meets ``refuse_small_body``; a PEC Cylinder 0.6 dx
    across meets ``_refuse_subcell`` on its ``sheet_bounds``; an Ex source at
    z = 0 on the PEC z_lo wall and an Ez source on an edge of a PEC Box meet
    ``refuse_dead_soft_sources``.  An NTFF box inside the PEC cavity meets
    ``admit_ntff`` in ``sim._dispatch_plan``.
    """
    with _refuses(match):
        plan_meep_projection(build())


def test_snap_declared_emits_the_cells_rfx_realizes_where_strict_refuses():
    """The strip and the 30.6 mm wall axis above under snap='declared': rfx warns and accepts, and so does the emitter.

    The strip's Block spans the cells rfx realizes, y from 4 to 6 mm, with its
    moved faces itemised under [box faces]; the wall axis is emitted as the
    31 cells rfx solves, so the Meep cell is rfx's grid.
    """
    with pytest.warns(UserWarning, match=r"y extent miss -0\.2 cells \(-9\.09090909091 %\)"):
        plan = plan_meep_projection(design_to_dict(_strip_off_the_nodes("declared")))
    (block,) = plan.objects
    assert block.is_metal
    assert _span(block, 0) == pytest.approx((2.0, 8.0)) and _span(block, 1) == pytest.approx((4.0, 6.0))
    assert _span(block, 2) == pytest.approx((4.0, 5.0))
    assert any(note.startswith("[box faces]") and "geometry[0] y_lo" in note and "geometry[0] y_hi" in note
               for note in plan.approximations)
    sim = _cavity(domain=_WALL_OFF_THE_CELLS, snap="declared")
    with pytest.warns(UserWarning, match="wall axis 'x'"):
        plan = plan_meep_projection(design_to_dict(sim))
    assert plan.n_cells == (31, 20, 15)
    assert tuple(p + 1 for p in plan.cell_pixels) == tuple(sim._build_grid().shape)


@pytest.mark.parametrize("build, match", _RFX_RUN_REFUSALS)
def test_rfx_run_refuses_each_design_of_the_table_with_the_same_text(build, match):
    """run() itself, one step with skip_preflight=True, refuses every design the table above refuses for it.

    The emitter calls run()'s steps one by one; this pins them to run(), so a
    refusal run() gains or drops before stepping shows here.
    """
    sim = simulation_from_design(build())
    with pytest.raises((RfxRefusal, ValueError, NotImplementedError), match=match):
        sim.run(n_steps=1, compute_s_params=False, skip_preflight=True)


def test_rfx_run_steps_the_designs_snap_declared_admits():
    """Under snap='declared' the strip and the 30.6 mm wall axis run a step in rfx, warning as the emitter does."""
    with pytest.warns(UserWarning, match=r"y extent miss -0\.2 cells \(-9\.09090909091 %\)"):
        _strip_off_the_nodes("declared").run(n_steps=1, compute_s_params=False, skip_preflight=True)
    with pytest.warns(UserWarning, match="wall axis 'x'"):
        _cavity(domain=_WALL_OFF_THE_CELLS, snap="declared").run(n_steps=1, compute_s_params=False,
                                                                 skip_preflight=True)


def _emitted_source(script: str) -> tuple[dict, str, dict]:
    """The script's waveform functions and constants, and the kind and params build() gives source_current."""
    tree = ast.parse(script)
    names = {"UNIT_M", "RESOLUTION", "COURANT", "C0", "DT_MEEP", "rfx_waveform", "source_current"}
    kept = [node for node in tree.body if getattr(node, "name", None) in names
            or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in names)]
    namespace: dict = {"math": math}
    exec(compile(ast.Module(body=kept, type_ignores=[]), "<emitted>", "exec"), namespace)
    (call,) = [node for node in ast.walk(tree)
               if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "source_current"]
    return namespace, ast.literal_eval(call.args[0]), ast.literal_eval(call.args[1])


@pytest.mark.parametrize("waveform", [
    GaussianPulse(f0=9.0e9, bandwidth=0.5, amplitude=2.0, cutoff=3.5),
    ModulatedGaussian(f0=8.0e9, bandwidth=0.4, amplitude=0.5),
    CWSource(f0=9.0e9, amplitude=1.5, ramp_steps=2),
])
def test_emitted_source_current_is_the_rfx_waveform_at_rfx_step_times(waveform):
    """Meep calls src_func at (n + 1/2)*dt for the D update of step n; it returns rfx's sample at n*dt.

    rfx's side is sampled as rfx's run samples it (float32 n*dt).  The
    tolerance, 1e-4 of the peak, covers float32 rounding; a missing or doubled
    half-step shift would leave a few percent of the peak at these carriers.
    """
    sim = Simulation(freq_max=12.0e9, domain=_DOMAIN, dx=_DX, boundary="pec", cpml_layers=0)
    sim.add_source(_SOURCE, "ez", waveform=waveform, amplitude_kind="current")
    sim.add_probe(_PROBE, "ez")
    namespace, kind, params = _emitted_source(emit_meep_script(design_to_dict(sim)))
    dt = float(sim._build_grid().dt)
    dt_meep = namespace["DT_MEEP"]
    assert dt_meep * namespace["UNIT_M"] / C0 == pytest.approx(dt, rel=1e-12)
    current = namespace["source_current"](kind, params)
    steps = 400
    rfx = np.asarray(waveform(jnp.arange(steps, dtype=jnp.float32) * dt), dtype=float)
    meep = np.array([current((n + 0.5) * dt_meep) for n in range(steps)])
    peak = float(np.max(np.abs(rfx)))
    assert peak > 0.1 * waveform.amplitude
    np.testing.assert_allclose(meep, rfx, rtol=0.0, atol=1.0e-4 * peak)


@pytest.mark.parametrize("mutate, match", [
    (lambda w: w.__setitem__("kind", "chirp"), "waveform kind 'chirp'"),
    (lambda w: w["params"].__setitem__("cutoff", 2.0), r"GaussianPulse cutoff=2\.0"),
    (lambda w: w["params"].__setitem__("bandwidth", 0.0), "bandwidth=0.0"),
    (lambda w: w.update(kind="cw_source", params={"f0": 9.0e9, "amplitude": 1.0, "ramp_steps": 2.5}),
     r"ramp_steps=2\.5"),
])
def test_waveforms_the_script_cannot_write_as_rfx_runs_them_refuse(mutate, match):
    doc = _mutated(lambda d: mutate(d["excitations"]["soft_sources"][0]["waveform"]))
    with _refuses(match):
        plan_meep_projection(doc)


def test_field_amplitude_kind_refuses():
    sim = Simulation(freq_max=12.0e9, domain=_DOMAIN, dx=_DX, boundary="pec", cpml_layers=0)
    sim.add_source(_SOURCE, "ez", waveform=_PULSE, amplitude_kind="field")
    sim.add_probe(_PROBE, "ez")
    with _refuses("amplitude_kind='field'"):
        plan_meep_projection(design_to_dict(sim))


@pytest.mark.parametrize("key, construct", [
    ("lumped_ports", "add_port"),
    ("msl_ports", "add_msl_port"),
    ("waveguide_ports", "add_waveguide_port"),
    ("coaxial_ports", "add_coaxial_port"),
    ("coaxial_matched_loads", "add_coaxial_matched_load"),
    ("coaxial_open_terminations", "add_coaxial_open_termination"),
    ("coaxial_pec_end_caps", "add_coaxial_pec_end_cap"),
    ("floquet_ports", "add_floquet_port"),
    ("lumped_rlc", "add_lumped_rlc"),
])
def test_every_port_family_refuses(key, construct):
    doc = design_to_dict(_cavity())
    doc["excitations"][key] = [{"name": "p"}]
    with _refuses(construct):
        plan_meep_projection(doc)


def test_real_lumped_port_and_tfsf_refuse():
    sim = _cavity()
    sim.add_port(position=(0.020, 0.010, 0.005), component="ez", impedance=50.0, excite=False)
    with _refuses("add_port"):
        plan_meep_projection(design_to_dict(sim))
    doc = design_to_dict(_cavity())
    doc["excitations"]["tfsf"] = {"kind": "x"}
    with _refuses("add_tfsf_source"):
        plan_meep_projection(doc)
    doc = design_to_dict(_cavity())
    doc["excitations"]["soft_sources"] = []
    with _refuses("no soft source"):
        plan_meep_projection(doc)


def test_flux_monitor_window_snaps_like_rfx():
    sim = _cavity()
    sim.add_flux_monitor(axis="x", coordinate=0.0152, freqs=np.array([8.0e9, 9.0e9, 10.0e9]),
                         size=(0.010, 0.006), center=(0.010, 0.008), name="plane")
    sim.add_flux_monitor(axis="z", coordinate=0.007, n_freqs=5, name="full")
    plan = plan_meep_projection(design_to_dict(sim))
    plane, full = plan.fluxes
    assert plane.center == pytest.approx((15.0, 10.0, 8.0)) and plane.size == pytest.approx((0.0, 10.0, 6.0))
    assert plane.freqs_hz == pytest.approx((8.0e9, 9.0e9, 10.0e9), rel=1e-6)
    assert full.size == pytest.approx((30.0, 20.0, 0.0))
    assert full.freqs_hz == pytest.approx(tuple(float(f) for f in default_frequency_grid(12.0e9, 5)))


def test_windowed_flux_dft_planes_and_current_moments_refuse():
    sim = _cavity()
    sim.add_flux_monitor(axis="x", coordinate=0.015, n_freqs=5, name="plane")
    doc = design_to_dict(sim)
    doc["observables"]["flux_monitors"][0]["dft_window"] = "hann"
    with _refuses("dft_window='hann'"):
        plan_meep_projection(doc)
    sim = _cavity()
    sim.add_dft_plane_probe(axis="z", coordinate=0.007, n_freqs=5)
    with _refuses("add_dft_plane_probe"):
        plan_meep_projection(design_to_dict(sim))
    doc = design_to_dict(_cavity())
    doc["observables"]["current_moments"] = [{"name": "m"}]
    with _refuses("add_current_moment_monitor"):
        plan_meep_projection(doc)
    doc = design_to_dict(_cavity())
    doc["observables"]["probes"] = []
    with _refuses("measure nothing"):
        plan_meep_projection(doc)


def test_ntff_box_becomes_six_outward_near2far_regions():
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_ntff_box((0.005, 0.005, 0.004), (0.025, 0.015, 0.011), freqs=[9.0e9])
    plan = plan_meep_projection(design_to_dict(sim))
    regions = {r.name: r for r in plan.near2far}
    assert sorted(regions) == sorted(f"ntff_{a}_{s}" for a in "xyz" for s in ("lo", "hi"))
    assert regions["ntff_x_lo"].weight == -1.0 and regions["ntff_x_hi"].weight == 1.0
    assert regions["ntff_x_lo"].center == pytest.approx((5.0, 10.0, 7.5))
    assert regions["ntff_x_lo"].size == pytest.approx((0.0, 10.0, 7.0))
    assert regions["ntff_z_hi"].center == pytest.approx((15.0, 10.0, 11.0))
    assert "get_farfield" in emit_meep_script(design_to_dict(sim))


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d["solver"].__setitem__("stencil_order", 4), "stencil_order=4"),
    (lambda d: d["solver"].__setitem__("solver", "adi"), "solver='adi'"),
    (lambda d: d["solver"].__setitem__("dt_pin", 1.0e-12), "pinned step"),
    (lambda d: d["solver"].__setitem__("interface_eps", "dual_cell"), "interface_eps"),
    (lambda d: d["mesh"].__setitem__("dx", None), "auto-mesh"),
    (lambda d: d["mesh"].__setitem__("dz_profile", {"container": "list", "values": [1e-3]}), "dz_profile"),
    (lambda d: d["domain"].__setitem__("mode", "2d_tmz"), "mode='2d_tmz'"),
    (lambda d: d.__setitem__("refinement", {"region": 1}), "add_refinement"),
    (lambda d: d.__setitem__("thin_conductors", [{"shape": 1}]), "add_thin_conductor"),
    (lambda d: d.__setitem__("pinned_sheets", [{"plane_index": 1}]), "add_pinned_sheet"),
    (lambda d: d.__setitem__("future_section", {}), "unknown keys"),
    (lambda d: d.__setitem__("schema", "rfx-design-ir/v1"), "schema 'rfx-design-ir/v1'"),
    (lambda d: d["non_portable"].append({"path": "geometry", "reason": "x"}), "non_portable path 'geometry'"),
    (lambda d: d["observables"]["probes"][0].__setitem__("extra", 1), "unknown keys"),
])
def test_document_level_refusals(mutate, match):
    doc = design_to_dict(_cavity())
    mutate(doc)
    with _refuses(match):
        plan_meep_projection(doc)


def test_unsupported_shape_kind_refuses():
    sim = _cavity()
    sim.add(Box((0.010, 0.005, 0.005), (0.012, 0.007, 0.007)), material="pec")
    doc = design_to_dict(sim)
    doc["geometry"][0]["shape"]["kind"] = "via"
    with _refuses("shape kind 'via'"):
        plan_meep_projection(doc)


def test_run_length_override_and_its_one_spelling():
    doc = design_to_dict(_cavity())
    assert plan_meep_projection(doc, n_timesteps=123).n_timesteps == 123
    with _refuses("both n_timesteps= and num_periods="):
        plan_meep_projection(doc, n_timesteps=10, num_periods=10.0)
    with _refuses("a run of 0 steps"):
        plan_meep_projection(doc, n_timesteps=0)


def test_header_itemises_every_approximation_and_the_settings_not_carried():
    sim = _cavity(boundary="cpml", cpml_layers=8)
    sim.add_flux_monitor(axis="x", coordinate=0.015, n_freqs=5, name="plane")
    doc = design_to_dict(sim)
    script = emit_meep_script(doc)
    ast.parse(script)
    header = ast.get_docstring(ast.parse(script))
    assert header.startswith("GENERATED BY rfx")
    assert f"emitter          : {MEEP_EMITTER_VERSION}" in header
    for tag in ("[units]", "[grid]", "[time step]", "[absorber]", "[averaging]", "[paint order]",
                "[source]", "[probes]", "[flux]", "[run length]", "[precision]", "[boundary]"):
        assert tag in header, tag
    for tag in ("[pad continuation]", "[box faces]", "[source band]", "GaussianSource"):
        assert tag not in header, tag
    for formula in ("src_func(t) = I((t - dt/2)*a/c)", "E += Cb*I(n*dt)/dV", "(n + 1/2)*dt",
                    "amplitude = -Z0/(field unit * a^2)", "no end truncation"):
        assert formula in " ".join(header.split()), formula
    assert "mp.CustomSource(src_func=source_current('gaussian_pulse', " in script
    for setting in ("subpixel_smoothing", "cpml_kappa_max", "snap=", "pec_occupancy_model"):
        assert setting in header, setting
    assert _approximations(script) == list(plan_meep_projection(doc).approximations)


def test_emission_and_refusals_do_not_mutate_the_document():
    doc = design_to_dict(_cavity())
    before = copy.deepcopy(doc)
    emit_meep_script(doc)
    doc["excitations"]["lumped_rlc"] = [{"name": "r"}]
    with _refuses("add_lumped_rlc"):
        emit_meep_script(doc)
    doc["excitations"]["lumped_rlc"] = []
    assert doc == before


def _yee_tm110_hz(n_x: int, n_y: int, dx: float, dt: float) -> float:
    """sin^2(w dt/2)/(c dt)^2 = sum sin^2(k dx/2)/dx^2 with k = (pi/(n_x dx), pi/(n_y dx), 0)."""
    s = math.sin(math.pi / (2 * n_x)) ** 2 + math.sin(math.pi / (2 * n_y)) ** 2
    return math.asin(C0 * dt * math.sqrt(s) / dx) / (math.pi * dt)


def _meep_python() -> str:
    """The Python that runs Meep: ``RFX_MEEP_PYTHON``, else this one when it imports meep."""
    python = os.environ.get("RFX_MEEP_PYTHON")
    if python is None:
        pytest.importorskip("meep")
        python = sys.executable
    return python


def _run_emitted(tmp_path, document: dict, name: str, *args: str, **emit) -> dict:
    """Emit *document*, run the script under Meep and return its JSON records."""
    script = tmp_path / f"{name}.py"
    script.write_text(emit_meep_script(document, **emit))
    output = tmp_path / f"{name}.json"
    completed = subprocess.run([_meep_python(), str(script), "--output", str(output), *args], capture_output=True,
                               text=True, timeout=900, cwd=tmp_path)
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    return json.loads(output.read_text())


_MEEP_LATTICE = """
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("emitted", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sim = module.build()
sim.init_sim()
volume = sim.fields.gv.surroundings()
lo, hi = volume.get_min_corner(), volume.get_max_corner()
with open(sys.argv[2], "w") as handle:
    json.dump([[lo.x(), lo.y(), lo.z()], [hi.x(), hi.y(), hi.z()]], handle)
"""


def _meep_corners(tmp_path, document: dict, **emit) -> np.ndarray:
    """Corners of the grid volume Meep builds for the emitted cell, read in the Meep process after init_sim()."""
    script = tmp_path / "lattice_meep.py"
    script.write_text(emit_meep_script(document, **emit))
    output = tmp_path / "lattice_meep.json"
    completed = subprocess.run([_meep_python(), "-c", _MEEP_LATTICE, str(script), str(output)], capture_output=True,
                               text=True, timeout=900, cwd=tmp_path)
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    return np.asarray(json.loads(output.read_text()), dtype=float)


@pytest.mark.slow
@pytest.mark.parametrize("unit_m, resolution", [(None, 1), (2.0e-3, 2)])
def test_meep_lays_its_lattice_on_rfx_padded_odd_grid(tmp_path, unit_m, resolution):
    """Meep's own grid volume of the emitted cell spans rfx's padded grid, pixel for pixel.

    A 21 x 20 x 15 mm CPML domain at dx = 1 mm with 6 layers on x_lo and 8
    on every other face has 35, 36 and 31 pixels: odd on x and z, with
    unequal pads on x.  The unit is 1 mm by default and 2 mm when passed,
    so the resolution is 1 and 2 and a = resolution * dx.  Meep's grid-volume
    corners, read in the Meep process after init_sim(), must be
    (-pad_lo, n + pad_hi) pixels on each axis in units of a, with the pads
    and cell counts taken from rfx's Grid.  A change in the emitter's
    geometry_center rule or in Meep's rounding of it moves a corner by half
    a pixel and fails, and so does a unit that is not resolution * dx.
    """
    sim = _cavity(boundary=BoundarySpec(x=Boundary(lo="cpml", hi="cpml", lo_thickness=6), y="cpml", z="cpml"),
                  cpml_layers=8, domain=(0.021, 0.020, 0.015))
    grid = sim._build_grid()
    pixels = tuple(int(n) - 1 for n in grid.shape)
    pads = tuple(int(p) for p in grid.axis_pads)
    assert pixels == (35, 36, 31) and pads == (6, 8, 8)
    expected = np.array([[-p for p in pads], [n - p for n, p in zip(pixels, pads)]], dtype=float) / resolution
    corners = _meep_corners(tmp_path, design_to_dict(sim), unit_m=unit_m)
    print(f"unit_m={unit_m}, resolution {resolution}: Meep grid volume {corners.tolist()}, "
          f"rfx padded grid {expected.tolist()}")
    np.testing.assert_allclose(corners, expected, rtol=0.0, atol=1.0e-9)


@pytest.mark.slow
def test_emitted_pec_cavity_rings_at_the_yee_tm110_frequency(tmp_path):
    """Run the emitted script under Meep; the Ez record rings at the lattice TM110.

    The 30 x 20 x 15 mm vacuum cavity at dx = 1 mm, driven by an Ez current
    off every symmetry plane, has one Ez mode between 8 and 10 GHz: TM110,
    whose resonance on this Yee lattice at rfx's time step is the closed form
    above (9.0043 GHz; the continuum value is 9.0076 GHz, 3.7e-4 higher).  The
    peak of the Hann-windowed, zero-padded spectrum of the 20000-step record
    must lie within 2e-4 of the lattice value, so a cell, wall or time step
    that put the resonance at the continuum value would fail.
    """
    payload = _run_emitted(tmp_path, design_to_dict(_cavity()), "cavity_meep", n_timesteps=20000)
    record = payload["probes"]["probe_0_ez"]
    values = np.asarray(record["values"])
    dt = payload["grid"]["dt_s"]
    assert payload["grid"]["n_steps"] == 20000 and values.size == 20000 and np.all(np.isfinite(values))
    assert dt == pytest.approx(0.99 * _DX / (C0 * math.sqrt(3.0)), rel=1e-9)
    padded = 1 << 21
    spectrum = np.abs(np.fft.rfft(values * np.hanning(values.size), padded))
    freqs = np.fft.rfftfreq(padded, dt)
    band = (freqs > 8.0e9) & (freqs < 10.0e9)
    measured = float(freqs[band][np.argmax(spectrum[band])])
    expected = _yee_tm110_hz(30, 20, _DX, dt)
    print(f"meep {payload['meep_version']}, numpy {payload['numpy_version']}: TM110 {measured:.6e} Hz, "
          f"Yee closed form {expected:.6e} Hz, relative {(measured - expected) / expected:+.2e}")
    assert measured == pytest.approx(expected, rel=2.0e-4)


def _first_excursion(values: np.ndarray) -> tuple[int, float, int]:
    """Sign and peak |value| of the first lobe, from the first sample above 1 % of the record's largest |value|
    to the next sign change, and the lobe's first index."""
    start = int(np.argmax(np.abs(values) > 0.01 * np.max(np.abs(values))))
    sign = int(np.sign(values[start]))
    stop = start
    while stop < values.size and int(np.sign(values[stop])) == sign:
        stop += 1
    return sign, float(np.max(np.abs(values[start:stop]))), start


def _probe_records(tmp_path, document: dict, name: str, steps: int, **emit) -> tuple[np.ndarray, np.ndarray, str]:
    """The probe's Ez record of *document* from the emitted Meep script and from rfx, *steps* steps each."""
    payload = _run_emitted(tmp_path, document, name, n_timesteps=steps, **emit)
    meep = FIELD_UNIT_V_PER_M * np.asarray(payload["probes"]["probe_0_ez"]["values"])
    result = simulation_from_design(document).run(n_steps=steps, compute_s_params=False, skip_preflight=True)
    rfx = np.asarray(result.time_series, dtype=float).reshape(steps, -1)[:, 0]
    assert meep.shape == rfx.shape == (steps,) and np.all(np.isfinite(meep)) and np.all(np.isfinite(rfx))
    return meep, rfx, payload["meep_version"]


def _compared(meep: np.ndarray, rfx: np.ndarray, version: str) -> tuple[int, float, int, float, float]:
    """Sign and peak of each first excursion (rfx, then Meep) and the relative RMS difference, printed."""
    rfx_sign, rfx_peak, rfx_start = _first_excursion(rfx)
    meep_sign, meep_peak, meep_start = _first_excursion(meep)
    rms = float(np.sqrt(np.mean((meep - rfx) ** 2) / np.mean(rfx ** 2)))
    print(f"meep {version}: first excursion rfx {rfx_sign:+d} peak {rfx_peak:.6e} V/m from step "
          f"{rfx_start}, meep {meep_sign:+d} peak {meep_peak:.6e} V/m from step {meep_start}, peak ratio "
          f"{meep_peak / rfx_peak - 1.0:+.2e}; relative RMS difference over {rfx.size} steps {rms:.2e}")
    return rfx_sign, rfx_peak, meep_sign, meep_peak, rms


@pytest.mark.slow
def test_emitted_source_drives_the_probe_as_rfx_does(tmp_path):
    """rfx and the emitted Meep script run one document; the probe's Ez records agree.

    The document is the vacuum PEC cavity above (30 x 20 x 15 mm, dx = 1 mm),
    an Ez current source with rfx's GaussianPulse (9 GHz, bandwidth 0.5,
    cutoff 3) and an Ez probe off every symmetry plane; rfx runs it as
    ``simulation_from_design(document).run(n_steps=2000)`` and the emitted
    script runs 2000 steps.  The two lattices, walls and time steps coincide,
    so the source current (waveform, half-step sample time, sign and Cb/dV
    normalisation) is what this compares.

    Predeclared bar, fixed before the first run and not moved after it: the
    first excursion of the probe's Ez record (from the first sample whose |Ez|
    exceeds 1 % of the record's largest |Ez| to the next sign change) has the
    same sign in both records, and its peak |Ez| agrees within 1 %.  The
    relative RMS difference over the whole record is printed, not judged.
    """
    meep, rfx, version = _probe_records(tmp_path, design_to_dict(_cavity()), "witness_meep", 2000)
    rfx_sign, rfx_peak, meep_sign, meep_peak, _ = _compared(meep, rfx, version)
    assert meep_sign == rfx_sign
    assert meep_peak == pytest.approx(rfx_peak, rel=1.0e-2)


@pytest.mark.slow
def test_box_faces_on_cell_faces_average_as_rfx_does(tmp_path):
    """The source Ez edge lies on the slab face and uses the emitted mean eps_r of 2.5.

    Predeclared bar, fixed before the first run and not moved after it: the
    probe's first excursion has the same sign in both records, its peak |Ez|
    agrees within 1e-4, and the relative RMS difference over the 2000 steps
    is within 1e-4.  If the bar fails, the [averaging] item of the generated
    header is what changes, not this bar.
    """
    sim = _cavity()
    sim.add_material("slab", eps_r=4.0)
    sim.add(Box((0.011, 0.0, 0.0), (0.015, 0.020, 0.015)), material="slab")
    meep, rfx, version = _probe_records(tmp_path, design_to_dict(sim), "averaging_meep", 2000)
    rfx_sign, rfx_peak, meep_sign, meep_peak, rms = _compared(meep, rfx, version)
    assert meep_sign == rfx_sign
    assert meep_peak == pytest.approx(rfx_peak, rel=1.0e-4)
    assert rms <= 1.0e-4


@pytest.mark.slow
def test_emitted_open_domain_writes_its_flux_and_far_field(tmp_path):
    """A soft source in a 20 mm CPML vacuum cube, one flux plane and a 12 mm NTFF box, 800 steps.

    The script runs its flux and near-to-far code and writes, per declared
    frequency, a finite non-zero flux and six far-field components in each
    requested direction.  No value is compared with rfx.
    """
    sim = Simulation(freq_max=12.0e9, domain=(0.020, 0.020, 0.020), dx=_DX, boundary="cpml", cpml_layers=8)
    sim.add_source((0.010, 0.010, 0.010), "ez", waveform=_PULSE, amplitude_kind="current")
    sim.add_probe((0.013, 0.010, 0.010), "ez")
    sim.add_flux_monitor(axis="x", coordinate=0.016, freqs=np.array([8.0e9, 9.0e9, 10.0e9]), size=(0.010, 0.010),
                         center=(0.010, 0.010), name="plane")
    sim.add_ntff_box((0.004, 0.004, 0.004), (0.016, 0.016, 0.016), freqs=[9.0e9, 10.0e9])
    payload = _run_emitted(tmp_path, design_to_dict(sim), "open_meep", "--theta-deg", "0", "45", "90",
                           "--phi-deg", "0", "90", n_timesteps=800)
    flux = np.asarray(payload["fluxes"]["plane"]["flux_meep_units"])
    assert flux.shape == (3,) and np.all(np.isfinite(flux)) and np.all(flux != 0.0)
    far = payload["near2far"]
    assert far["freqs_hz"] == pytest.approx([9.0e9, 10.0e9], rel=1e-6)
    assert [(d["theta_deg"], d["phi_deg"]) for d in far["directions"]] == [
        (0.0, 0.0), (0.0, 90.0), (45.0, 0.0), (45.0, 90.0), (90.0, 0.0), (90.0, 90.0)]
    for direction in far["directions"]:
        fields = np.asarray(direction["ex_ey_ez_hx_hy_hz_meep_units"])
        assert fields.shape == (2, 6, 2) and np.all(np.isfinite(fields)) and np.any(fields != 0.0)
    print(f"meep {payload['meep_version']}: flux {flux.tolist()}")
