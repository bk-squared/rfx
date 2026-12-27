"""The scene-change tool: its rewrites, scenes that pass, and known defects it finds."""

from types import SimpleNamespace

import numpy as np
import pytest

from rfx import Box, Cylinder, DebyePole, PolylineWire, Simulation, Sphere, export_geometry_sdf
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import design_to_dict, simulation_from_design
from rfx.sources.sources import GaussianPulse
from tests._scene_changes import (
    TURNS, Unmapped, assert_moved, assert_same, change_leaf, compare, leaf, leaves, mirror, run_pair,
    same_document, scale_drive, shift, swap, turn)

FREQS = np.array([6e9, 9e9])
PULSE = GaussianPulse(f0=8e9, bandwidth=.8)
MIRRORS = tuple(mirror(a) for a in "xyz")
FACES = {
    "pec": "pec",
    "pmc": BoundarySpec(x=Boundary("pmc", "pec"), y="pec", z=Boundary("pec", "pmc")),
    "periodic": BoundarySpec(x="periodic", y="periodic", z="cpml"),
    "cpml": "cpml",
}


def named(changes):
    return [pytest.param(change, id=change.name) for change in changes]


def box_scene(faces="cpml", port=False):
    """A dielectric box off centre, one point source or lumped port, an E and an H probe."""
    sim = Simulation(freq_max=15e9, domain=(.014, .012, .010), dx=1e-3, cpml_layers=6, boundary=FACES[faces])
    sim.add_material("block", eps_r=4.)
    sim.add(Box((.004, .003, .002), (.009, .007, .006)), material="block")
    if port:
        sim.add_port((.003, .008, .007), "ez", impedance=50., waveform=PULSE)
    else:
        sim.add_source((.003, .008, .007), "ez", waveform=PULSE)
    sim.add_probe((.011, .004, .003), "ex")
    sim.add_probe((.010, .009, .004), "hy")
    return sim


def mixed_scene():
    """Many kinds of entries. It is rewritten, never run."""
    sim = Simulation(
        freq_max=15e9, domain=(.024, .020, .016), dx=1e-3, cpml_layers=6, snap="declared",
        boundary=BoundarySpec(x=Boundary("cpml", "pec"), y=Boundary("pmc", "cpml"), z="cpml"))
    sim.add_material("lossy", eps_r=4., sigma=.02, debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
    sim.add(Box((.004, .004, .004), (.009, .008, .007)), material="lossy")
    sim.add(Cylinder((.013, .010, .008), .003, .006, axis="y"), material="lossy")
    sim.add(Sphere((.017, .013, .009), .002), material="pec")
    sim.add(PolylineWire(((.003, .015, .003), (.003, .015, .011), (.009, .015, .011)), .0005), material="pec")
    sim.add_thin_conductor(Box((.012, .003, .013), (.018, .008, .013)), sigma_bulk=1e4, thickness=1e-6)
    sim.add_source((.006, .010, .012), "ex", waveform=PULSE)
    sim.add_source((.0115, .010, .0125), "ez", waveform=PULSE)
    sim.add_probe((.018, .006, .006), "hy")
    sim.add_probe((.0175, .006, .006), "ex")
    sim.add_port((.015, .005, .012), "ey", impedance=50., waveform=PULSE)
    sim.add_lumped_rlc((.007, .012, .005), "ez", R=50., L=1e-9, C=1e-13)
    sim.add_dft_plane_probe(axis="y", coordinate=.009, component="hy", freqs=FREQS, name="plane")
    sim.add_flux_monitor(axis="z", coordinate=.010, freqs=FREQS, name="flux", size=(.006, .004), center=(.010, .009))
    return sim


def graded_scene():
    """Unequal cells along z, periodic along x."""
    sim = Simulation(freq_max=15e9, domain=(.020, .016, 0), dx=1e-3, cpml_layers=6,
                     dz_profile=np.array([1e-3] * 8 + [.8e-3] * 5 + [1e-3] * 7),
                     boundary=BoundarySpec(x="periodic", y="cpml", z="cpml"))
    sim.add_material("block", eps_r=4.)
    sim.add(Box((.004, .004, .004), (.009, .009, .008)), material="block")
    sim.add_source((.006, .010, .012), "ez", waveform=PULSE)
    sim.add_probe((.012, .006, .006), "hy")
    return sim


def guide_scene(domain=(.040, .016, .008), direction="+x", position=.010):
    """One TE10 port in an empty guide along x."""
    sim = Simulation(freq_max=17e9, domain=domain, dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
    sim.add_waveguide_port(position, direction=direction, mode=(1, 0), mode_type="TE", f0=14e9, bandwidth=.4,
                           freqs=np.array([13e9, 15e9]))
    sim.add_probe((.024, .006, .003), "ez")
    return sim


def plane_wave_scene(slab=True):
    """A plane wave along x in a periodic cell, empty or with half a slab."""
    sim = Simulation(freq_max=15e9, domain=(.030, .004, .004), dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    if slab:
        sim.add_material("slab", eps_r=3.)
        sim.add(Box((.013, 0, 0), (.017, .002, .004)), material="slab")
    sim.add_tfsf_source(f0=8e9, bandwidth=.8, polarization="ez", direction="+x", margin=3)
    sim.add_probe((.010, .001, .002), "ez")
    return sim


def floquet_scene():
    """A Floquet port along z over a periodic cell with a dielectric block off centre."""
    sim = Simulation(freq_max=15e9, domain=(.008, .006, .020), dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    sim.add_material("block", eps_r=4.)
    sim.add(Box((.001, .001, .010), (.004, .003, .013)), material="block")
    sim.add_floquet_port(.005, axis="z", f0=8e9, bandwidth=.8)
    sim.add_probe((.005, .004, .008), "ex")
    sim.add_probe((.002, .004, .015), "hy")
    return sim


def drilled_block():
    """A dielectric block with a round hole along z. Only its shape is read."""
    sim = Simulation(freq_max=9e9, domain=(.024,) * 3, dx=1e-3, boundary="pec")
    sim.add_material("block", eps_r=6.)
    sim.add(Box((.004, .003, .003), (.017, .021, .021)), material="block")
    sim.add(Cylinder((.012,) * 3, .0035, .018, axis="z"), material="vacuum")
    return sim


ROUND_TRIPS = {
    "mixed": (mixed_scene, (*TURNS, *MIRRORS, scale_drive(2.))),
    "graded": (graded_scene, (*TURNS, *MIRRORS, shift("x", 5), scale_drive(-.5))),
    "guide": (guide_scene, (*TURNS, *MIRRORS, scale_drive(-4.))),
    "plane_wave": (plane_wave_scene, (turn("xzy"), *MIRRORS, shift("y", 2), shift("z", -3), scale_drive(2.))),
    "box": (lambda: box_scene("periodic"), (swap(0, 0), shift("x", 9), shift("y", -4))),
}


@pytest.mark.parametrize("scene, change", [
    pytest.param(scene, change, id=f"{name}-{change.name}")
    for name, (scene, changes) in ROUND_TRIPS.items() for change in changes])
def test_a_change_and_its_inverse_give_the_document_back(scene, change):
    first = design_to_dict(scene())
    changed = change.document(first)
    assert not same_document(first, changed)
    simulation_from_design(changed)
    assert same_document(first, change.inverse().document(changed))


def test_a_turn_moves_places_components_and_signs():
    changed = turn("yxz").document(design_to_dict(mixed_scene()))
    assert changed["domain"]["extent"] == [.020, .024, .016]
    assert changed["boundary"]["spec"]["y"]["hi"] == "pec" and changed["boundary"]["spec"]["x"]["lo"] == "pmc"
    assert changed["geometry"][0]["shape"]["params"]["corner_hi"] == [.008, .009, .007]
    assert changed["geometry"][1]["shape"]["params"]["axis"] == "x"
    probe = changed["observables"]["probes"][0]
    assert (probe["position"], probe["component"]) == ([.006, .018, .006], "hx")
    assert turn("yxz").sign("hy") == -1 and turn("yxz").sign("ex") == 1 and turn("yzx").sign("hy") == 1


def test_a_mirror_keeps_the_edge_and_turns_the_vectors():
    first = design_to_dict(mixed_scene())
    changed = mirror("x").document(first)
    probes, sources = changed["observables"]["probes"], changed["excitations"]["soft_sources"]
    assert changed["boundary"]["spec"]["x"]["lo"] == "pec" and changed["boundary"]["spec"]["x"]["hi"] == "cpml"
    assert changed["geometry"][0]["shape"]["params"]["corner_lo"] == [.015, .004, .004]
    assert probes[1]["position"][0] == pytest.approx(.0065) and sources[0]["position"][0] == pytest.approx(.017)
    signs = [mirror("x").sign(c) for c in ("ex", "ey", "hx", "hy")]
    assert signs == [-1, 1, 1, -1]
    amplitudes = [[s["waveform"]["params"]["amplitude"] for s in d["excitations"]["soft_sources"]]
                  for d in (first, changed)]
    assert amplitudes[1] == [-amplitudes[0][0], amplitudes[0][1]]


def test_every_leaf_changes_or_says_why_not():
    document = design_to_dict(mixed_scene())
    changed, kept = [], {}
    for path, value in leaves(document):
        try:
            other = dict(leaves(change_leaf(document, path)))
        except Unmapped as refusal:
            kept[path] = str(refusal)
        else:
            assert other[path] != value, path
            changed.append(path)
    assert all(reason.startswith(f"{path}: ") and len(reason) > len(path) + 9 for path, reason in kept.items())
    assert not [path for path in kept if "could not be rebuilt" in kept[path]]
    assert {"geometry[1].shape.params.radius", "excitations.lumped_rlc[0].C", "mesh.dx", "boundary.spec.x.hi",
            "observables.probes[0].component", "materials.lossy.debye_poles[0].tau"} <= set(changed)


@pytest.mark.parametrize("scene, change, entry", [
    pytest.param(mixed_scene, shift("x", 1), "boundary.spec.x", id="shift needs a period"),
    pytest.param(plane_wave_scene, turn("yxz"), "excitations.tfsf.direction", id="plane wave off x"),
    pytest.param(guide_scene, swap(), "excitations", id="swap of a port"),
    pytest.param(box_scene, swap(0, 1), "observables.probes[1].component", id="swap with an H probe"),
    pytest.param(box_scene, leaf("geometry[7].shape"), "geometry[7].shape", id="no such leaf"),
])
def test_a_refusal_names_the_entry(scene, change, entry):
    with pytest.raises(Unmapped) as refusal:
        change.document(design_to_dict(scene()))
    assert str(refusal.value).startswith(f"{entry}: ")


def test_an_unknown_entry_is_refused():
    document = design_to_dict(box_scene())
    document["observables"]["probes"][0]["tilt"] = 1.
    with pytest.raises(Unmapped, match=r"observables\.probes\[0\]\.tilt"):
        mirror("x").document(document)


def test_a_scene_that_reads_nothing_is_no_evidence():
    sim = box_scene()
    with pytest.raises(ValueError, match=r"record\.e: both results are zero"):
        compare(run_pair(sim, mirror("x"), n_steps=1))


def canned(**results):
    return SimpleNamespace(**{name: np.array(value) for name, value in results.items()})


@pytest.mark.parametrize("first, second, name", [
    pytest.param(canned(s_params=np.ones((2, 2, 1))), canned(s_params=np.ones((1, 1, 1))), "s_params",
                 id="fewer ports"),
    pytest.param(canned(time_series=[[1 + 1j, 1.]]), canned(time_series=[[1 - 1j, 1.]]), "record.e",
                 id="complex record"),
    pytest.param(canned(time_series=np.ones((1_000_000, 2))), canned(time_series=np.zeros((1_000_000, 2))),
                 "record.e", id="long record lost"),
    pytest.param(canned(time_series=np.ones((9, 2)), s_params=np.ones((2, 2, 1))),
                 canned(time_series=np.ones((9, 2))), "s_params", id="one result missing"),
    pytest.param({"a": [1.]}, {"a": [1.], "b": [10.]}, "b", id="one array more"),
    pytest.param({"a": [1.], "preflight": [2.]}, {"a": [1.], "preflight": [50.]}, "preflight",
                 id="array named preflight"),
])
def test_different_results_do_not_pass(first, second, name):
    sim = Simulation(freq_max=15e9, domain=(.006,) * 3, dx=1e-3, boundary="pec")
    for x in (.002, .004):
        sim.add_port((x, .003, .003), "ez", impedance=50., waveform=PULSE)
        sim.add_probe((x, .002, .003), "ez")

    def pair(*results):
        left = iter(results)
        return run_pair(sim, mirror("y"), run=lambda _: next(left))

    assert_same(pair(first, first))
    assert compare(pair(first, second))[name] >= 1
    with pytest.raises(AssertionError, match=rf"changes {name} by"):
        assert_same(pair(first, second))


@pytest.mark.parametrize("faces", FACES)
@pytest.mark.parametrize("change", named([turn("yzx"), turn("yxz"), mirror("x"), mirror("z")]))
def test_a_box_scene_reads_the_same(faces, change):
    assert_same(run_pair(box_scene(faces), change, n_steps=300))


@pytest.mark.parametrize("faces, change", [
    pytest.param("periodic", shift("x", 9), id="shift over the seam"),
    pytest.param("pec", scale_drive(-3.), id="scale_drive"),
    pytest.param("cpml", swap(0, 0), id="swap"),
])
def test_a_box_scene_reads_the_same_after_other_changes(faces, change):
    assert_same(run_pair(box_scene(faces), change, n_steps=300))


@pytest.mark.parametrize("change", named([turn("zxy"), turn("zyx"), mirror("y")]))
def test_planes_flux_and_far_field_map_back(change):
    sim = box_scene()
    for name, axis, component in (("e", "x", "ez"), ("h", "z", "hx")):
        sim.add_dft_plane_probe(axis=axis, coordinate=.008, component=component, freqs=FREQS, name=name)
    sim.add_flux_monitor(axis="y", coordinate=.009, freqs=FREQS, name="out")
    sim.add_ntff_box((.001,) * 3, (.013, .011, .009), freqs=FREQS)
    found = assert_same(run_pair(sim, change, n_steps=300))
    assert {"record.e", "record.h", "plane.e", "plane.h", "flux.out", "far_field"} <= set(found)


@pytest.mark.parametrize("change", named([turn("xzy"), mirror("y"), mirror("x")]))
def test_the_cross_section_maps_back(change):
    sim = Simulation(freq_max=15e9, domain=(.018,) * 3, dx=1e-3, cpml_layers=6, boundary="cpml")
    sim.add_material("block", eps_r=3.)
    sim.add(Box((.007, .006, .007), (.011, .010, .012)), material="block")
    sim.add_tfsf_source(f0=8e9, bandwidth=.6, polarization="ez", direction="+x", margin=3, closed_box=True)
    sim.add_probe((.006, .008, .009), "ez")
    sim.add_ntff_box((.001,) * 3, (.017,) * 3, freqs=FREQS)
    assert {"record.e", "rcs"} <= set(assert_same(run_pair(sim, change, n_steps=300)))


@pytest.mark.parametrize("change", named([shift("y", 1), scale_drive(-3.), mirror("x")]))
def test_a_plane_wave_scene_reads_the_same(change):
    assert_same(run_pair(plane_wave_scene(), change, n_steps=300))


@pytest.mark.parametrize("change", named([turn("zxy"), turn("xzy"), mirror("x"), mirror("y"), mirror("z"),
                                         shift("x", 5), shift("y", -4)]))
def test_a_floquet_port_scene_reads_the_same(change):
    assert_same(run_pair(floquet_scene(), change, n_steps=300))


@pytest.mark.parametrize("change", named([turn("yzx"), turn("xzy"), mirror("z")]))
def test_lumped_port_reflection_maps_back(change):
    found = assert_same(run_pair(box_scene(port=True), change, n_steps=300, compute_s_params=True,
                                 s_param_freqs=FREQS))
    assert "s_params" in found


def test_microstrip_reflection_maps_back():
    sim = Simulation(freq_max=10e9, domain=(.030, .012, .006), dx=1e-3, cpml_layers=6, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary("pec", "cpml")))
    sim.add_material("board", eps_r=3.)
    sim.add(Box((0, 0, 0), (.030, .012, .002)), material="board")
    sim.add(Box((.006, .004, .002), (.024, .008, .002)), material="pec")
    sim.add_msl_port((.006, .006, 0.), direction="+x", width=.004, height=.002, waveform=PULSE,
                     n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    pair = run_pair(sim, turn("yxz"), run=lambda s: s.compute_msl_s_matrix(n_steps=200, freqs=FREQS))
    assert "s_params" in assert_same(pair)


def test_a_changed_box_moves_the_record():
    assert_moved(run_pair(box_scene(), leaf("geometry[0].shape.params.corner_hi[0]"), n_steps=200),
                 "record.e", at_least=1e-2)


@pytest.mark.parametrize("change", named([*TURNS, *MIRRORS]))
@pytest.mark.parametrize("direction", ["+x", "-x"])
def test_a_waveguide_port_launches_the_same_in_every_direction(direction, change):
    sim = guide_scene(direction=direction, position=.020)
    sim.add_probe((.012, .006, .003), "ez")
    assert_same(run_pair(sim, change, n_steps=300, compute_s_params=False))


@pytest.mark.parametrize("change", named([turn("yxz"), turn("zxy"), mirror("x")]))
def test_a_waveguide_s_matrix_maps_back(change):
    sim = guide_scene()
    sim.add_waveguide_port(.032, direction="-x", mode=(1, 0), mode_type="TE", f0=14e9, bandwidth=.4,
                           freqs=np.array([13e9, 15e9]))
    sim.add_material("block", eps_r=3.)
    sim.add(Box((.018, .004, 0), (.022, .012, .008)), material="block")
    pair = run_pair(sim, change, run=lambda s: s.compute_waveguide_s_matrix(n_steps=600, normalize=False))
    assert "s_params" in assert_same(pair)


@pytest.mark.parametrize("change", named([mirror("z"), mirror("x")]))
def test_a_coaxial_port_launches_the_same_from_both_faces(change):
    sim = Simulation(freq_max=18e9, domain=(.012, .012, .042), dx=1e-3 / 3, cpml_layers=8)
    sim.add_coaxial_port((.006, .006, .006), face="top", pin_length=2e-3)
    for z in (.003, .012):
        sim.add_probe((.0075, .006, z), "ex")
    assert "s_params" in assert_same(run_pair(sim, change, n_steps=400, s_param_freqs=np.array([8e9, 16e9])))


def test_a_wall_at_the_far_end_reflects_a_plane_wave():
    assert_moved(run_pair(plane_wave_scene(slab=False), leaf("boundary.spec.x.hi"), n_steps=300),
                 "record.e", at_least=.1)


def exported_distance(sim):
    return {"distance": np.asarray(export_geometry_sdf(sim, resolution=.024 / 24.5))}


@pytest.mark.parametrize("path", ["geometry[0].shape.params.corner_lo[1]", "geometry[1].shape.params.radius"])
def test_the_distance_export_sees_a_changed_shape(path):
    assert_moved(run_pair(drilled_block(), leaf(path), run=exported_distance), at_least=.05)
