"""Change one declared input at a time and look at every consumer of the design (#1961).

For every changeable position in each scene, require a changed output or a refusal naming the input.
A documented non-use applies only to the specified consumer or scene. Warnings alone cannot show use.
Print each untested path and its reason with pytest -s. Unset options need their own scenes.

Only measured quantities of a run count as its output. A result also repeats some inputs (a monitor holds its window and
its frequencies, a script the hash of the design), and an input that reaches nothing but its own copy is dropped all the
same.
"""

import dataclasses
import re
import warnings
from typing import Any, Callable, NamedTuple

import jax
import numpy as np
import pytest

from rfx import Box, Cylinder, DebyePole, LorentzPole, Simulation, Sphere, export_geometry_sdf
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import ConfigurationWarning, RfxUnsupported
from rfx.interop import design_to_dict, emitters, simulation_from_design
from rfx.sources.sources import GaussianPulse
from tests._scene_changes import Unmapped, change_leaf, leaves
from tests.contracts.test_design_in_records import RECORDS

FREQS = np.array([6e9, 9e9])
PULSE = GaussianPulse(f0=8e9, bandwidth=.8)
STEPS, GUIDE_STEPS, LINE_STEPS = 40, 120, 400
CACHED = 16
"""How many changed inputs share compiled functions. One is nine times slower, and all of them take 2 GiB."""
FIELDS = ("ex", "ey", "ez", "hx", "hy", "hz")
FLUX_SUMS = ("e1_dft", "e2_dft", "h1_dft", "h2_dft")
BOX_FACES = ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")


def bodies(**mesh):
    """Dispersive, lossy, magnetic and metal bodies, a film, a load and a point source between two kinds of wall."""
    sim = Simulation(**{"freq_max": 15e9, "domain": (.012, .010, .009), "dx": 1e-3, "snap": "declared",
                        "boundary": BoundarySpec(x=Boundary("cpml", "pec"), y=Boundary("pmc", "pec"), z="pec"),
                        "cpml_layers": 4, **mesh})
    sim.add_material("lossy", eps_r=4., sigma=.02, debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
    sim.add_material("ferrite", eps_r=2., mu_r=1.5)
    sim.add(Box((.003, .002, .002), (.005, .004, .004)), material="lossy")
    sim.add(Cylinder((.008, .007, .003), .0015, .004, axis="z"), material="ferrite")
    sim.add(Sphere((.009, .003, .006), .0015), material="ferrite")
    sim.add(Box((.007, .002, .002), (.009, .003, .003)), material="pec")
    sim.add_thin_conductor(Box((.002, .006, .007), (.005, .008, .007)), sigma_bulk=1e4, thickness=1e-6)
    sim.add_source((.005, .005, .005), "ez", waveform=PULSE)
    sim.add_lumped_rlc((.007, .005, .005), "ez", R=50., L=1e-9, C=1e-13)
    sim.add_probe((.006, .004, .006), "ex")
    return sim


def monitors(**mesh):
    """Two lumped ports, an E and an H probe, a plane on the default frequencies and a tapered flux window."""
    sim = Simulation(**{"freq_max": 15e9, "domain": (.012, .010, .009), "dx": 1e-3, "boundary": "pec",
                        "cpml_layers": 0, **mesh})
    sim.add_port((.003, .005, .004), "ez", impedance=50., waveform=PULSE)
    sim.add_port((.009, .005, .004), "ez", impedance=80., waveform=GaussianPulse(f0=7e9, bandwidth=.7))
    sim.add_probe((.005, .004, .005), "ez")
    sim.add_probe((.007, .006, .004), "hy")
    sim.add_dft_plane_probe(axis="y", coordinate=.006, component="hx", n_freqs=3, name="plane")
    sim.add_flux_monitor(axis="x", coordinate=.006, freqs=FREQS, name="flux", size=(.006, .004), center=(.005, .004),
                         dft_window="tukey", dft_window_alpha=.5)
    return sim


def board():
    """Two lumped ports of different impedance on a strip over a lossy board."""
    sim = Simulation(freq_max=10e9, domain=(.016, .012, .008), dx=1e-3, cpml_layers=6, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary("pec", "cpml")))
    sim.add_material("board", eps_r=3., sigma=.01)
    sim.add(Box((.002, .002, 0), (.014, .010, .002)), material="board")
    sim.add(Box((.004, .005, .002), (.012, .007, .002)), material="pec")
    sim.add_port((.004, .006, .001), "ez", impedance=50., waveform=PULSE)
    sim.add_port((.012, .006, .001), "ez", impedance=80., waveform=GaussianPulse(f0=7e9, bandwidth=.7))
    return sim


def microstrip():
    """A line with a microstrip port at each end."""
    sim = Simulation(freq_max=10e9, domain=(.030, .012, .006), dx=1e-3, cpml_layers=6, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary("pec", "cpml")))
    sim.add_material("board", eps_r=3.)
    sim.add(Box((0, 0, 0), (.030, .012, .002)), material="board")
    sim.add(Box((.006, .004, .002), (.024, .008, .002)), material="pec")
    for x, direction in ((.006, "+x"), (.024, "-x")):
        sim.add_msl_port((x, .006, 0.), direction=direction, width=.004, height=.002, waveform=PULSE,
                         n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    return sim


def cavity():
    """What the Meep export takes: three kinds of dielectric, a point source, a probe and a flux plane."""
    sim = Simulation(freq_max=15e9, domain=(.016, .014, .012), dx=1e-3, boundary="pec", cpml_layers=0)
    sim.add_material("resonant", eps_r=4., lorentz_poles=[LorentzPole(omega_0=1e11, delta=1e10, kappa=1e22)])
    sim.add_material("wet", eps_r=3., sigma=.02)
    sim.add_material("ferrite", eps_r=2., mu_r=1.5)
    sim.add(Box((.003, .003, .003), (.007, .006, .006)), material="resonant")
    sim.add(Box((.010, .002, .002), (.013, .005, .005)), material="wet")
    sim.add(Cylinder((.011, .009, .004), .002, .004, axis="z"), material="ferrite")
    sim.add_source((.005, .008, .006), "ez", waveform=PULSE)
    sim.add_probe((.008, .005, .008), "ex")
    sim.add_flux_monitor(axis="z", coordinate=.009, freqs=FREQS, name="flux")
    return sim


def guide():
    """A slab in a rectangular guide between two waveguide ports."""
    sim = Simulation(freq_max=15e9, domain=(.060, .022, .010), dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
    sim.add_material("slab", eps_r=4.)
    sim.add(Box((.025, 0, 0), (.035, .022, .010)), material="slab")
    sim.add_waveguide_port(.010, direction="+x", f0=10e9, bandwidth=.3, n_freqs=5, name="left")
    sim.add_waveguide_port(.050, direction="-x", f0=10e9, bandwidth=.3, n_freqs=5, name="right")
    return sim


def dipole():
    """Two metal arms on a lumped port inside a far-field box."""
    sim = Simulation(freq_max=3e9, domain=(.120, .120, .160), dx=2e-3, boundary="cpml", cpml_layers=8)
    for z in (.0605, .0995):
        sim.add(Cylinder((.060, .060, z), .002, .035, axis="z"), material="pec")
    sim.add_port((.060, .060, .078), "ez", impedance=73., extent=.004, waveform=GaussianPulse(f0=1.5e9, bandwidth=.8))
    sim.add_ntff_box((.020, .020, .020), (.100, .100, .140), freqs=[1.5e9])
    return sim


def wave():
    """A plane wave in a closed box on a pinned sheet and a block, inside a far-field box."""
    sim = Simulation(freq_max=15e9, domain=(.024, .018, .018), dx=1e-3, cpml_layers=4, boundary="cpml")
    sim.add_material("block", eps_r=3., chi3=1.)
    sim.add(Box((.010, .008, .008), (.013, .010, .010)), material="block")
    sim.add_pinned_sheet(plane_index=9, i_range=(8, 10), j_range=(8, 10), normal_axis=0)
    sim.add_tfsf_source(f0=8e9, bandwidth=.8, margin=5, closed_box=True)
    sim.add_ntff_box((.001, .001, .001), (.023, .017, .017), freqs=[6e9, 9e9])
    sim.add_dft_plane_probe(axis="x", coordinate=.008, component="ez", n_freqs=3, name="band")
    sim.add_probe((.008, .008, .008), "ez")
    return sim


def cell(*, n_freqs=3, **analysis):
    """End the slab inside both periodic axes and sample the default frequency band."""
    sim = Simulation(freq_max=15e9, domain=(.006, .006, .014), dx=1e-3, cpml_layers=4,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    sim.add_material("slab", eps_r=3., chi3=1e3)
    sim.add(Box((0, 0, .007), (.004, .004, .009)), material="slab")
    sim.add_floquet_port(.004, axis="z", f0=8e9, bandwidth=.8, n_freqs=n_freqs, **analysis)
    sim.add_probe((.003, .003, .011), "ex")
    sim.add_dft_plane_probe(axis="z", coordinate=.011, component="ex", n_freqs=3, name="band")
    return sim


def coax():
    """A coaxial feed whose pin fills one cell."""
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .056), dx=1e-3, cpml_layers=4, boundary="cpml")
    sim.add_coaxial_port((.0065, .0065, .004), face="top", pin_length=0., waveform=PULSE)
    sim.add_probe((.0075, .007, .012), "ex")
    return sim


def driven_guide():
    """A partial slab breaks the transverse symmetry of the driven guide."""
    sim = Simulation(freq_max=20e9, domain=(.030, .012, .006), dx=1e-3, cpml_layers=4,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
    sim.add_material("slab", eps_r=2.)
    sim.add(Box((.013, 0, 0), (.016, .009, .004)), material="slab")
    for x, direction, name, amplitude in ((.006, "+x", "left", 1.), (.024, "-x", "right", 0.)):
        sim.add_waveguide_port(x, direction=direction, n_freqs=3, f0=15e9, bandwidth=.5, probe_offset=4, ref_offset=2,
                               amplitude=amplitude, name=name)
    sim.add_probe((.020, .006, .003), "ez")
    return sim


def refined(*, tau=.5):
    """A box whose lower part has a finer grid."""
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .020), dx=1e-3, cpml_layers=0, boundary="pec")
    sim.add_source((.004, .006, .006), "ez", waveform=PULSE)
    sim.add_probe((.008, .006, .006), "ez")
    sim.add_refinement(z_range=(0., .014), ratio=2, tau=tau, validation="research")
    return sim


GRADED_DOMAIN = (.012, .010, 0)


def graded_monitors():
    return monitors(domain=GRADED_DOMAIN, dz_profile=np.array([1e-3] * 3 + [.9e-3] * 3 + [1e-3] * 3))


def graded_bodies():
    """Resolve the PEC volume after a width change and both displacements of the film midpoint."""
    widths = np.array([1., 1., .9, 1.1, 1., 1.1, .9, .9, .8]) * 1e-3
    return bodies(domain=GRADED_DOMAIN, dz_profile=widths)


def _record(kind):
    def read(document, sim, folder):
        return RECORDS[kind](folder / kind, sim).get("design")
    return read


def _script(emitter):
    def read(document, sim, folder):
        return re.sub(r"\b[0-9a-f]{64}\b", "", getattr(emitters, emitter)(document))
    return read


def _steps(sim):
    """Wait for the guide probe to see the nonlinear response and the coaxial pulse to cross its planes twice."""
    if sim._waveguide_ports:
        return GUIDE_STEPS
    return LINE_STEPS if sim._coaxial_ports else STEPS


def _measured(run):
    def read(document, sim, folder):
        result = run(sim)
        state = getattr(result, "state", None)
        planes = getattr(result, "dft_planes", None) or {}
        fluxes = getattr(result, "flux_monitors", None) or {}
        guides = getattr(result, "waveguide_sparams", None) or {}
        ports = getattr(result, "waveguide_ports", None) or {}
        far = getattr(result, "ntff_data", None)
        return {"far": {} if far is None else {name: getattr(far, name) for name in BOX_FACES},
                "guides": {name: [guide.s11, guide.s21, guide.s_driven] for name, guide in guides.items()},
                "guide_probes": {name: [port.v_probe_t, port.i_probe_t] for name, port in ports.items()},
                "time_series": result.time_series, "s_params": getattr(result, "s_params", None),
                "state": {} if state is None else {n: getattr(state, n) for n in state._fields if n[:2] in FIELDS},
                "planes": {name: plane.accumulator for name, plane in planes.items()},
                "fluxes": {name: [getattr(flux, part) for part in FLUX_SUMS] for name, flux in fluxes.items()}}
    return read


NOT_READ_BY_A_RUN = {
    "solver.snap": "decides whether a size off the mesh is refused, not what is solved",
    "solver.pec_occupancy_model": "applies to a relaxed metal passed to forward(), not to a declared one",
    "*.allow_in_absorber": "a permission; these entries stand clear of the absorber",
}
COUNT_WITH_FREQS = "add_flux_monitor: the number of frequencies if freqs is None, and freqs is given"
NO_ABSORBER = "every wall of this box is metal, so it has no absorber"
BOARD_EDGE = "the board ends at the domain, and one cell more lies outside"
SHAPES_ONLY = "the distance field shows shapes, not what they are made of or how they are driven"
PULSE_GIVEN = {"domain.freq_max": "with dx= and a waveform given it sets no cell, step or pulse; it bounds and labels"}
MONITORS = {"boundary.legacy": NO_ABSORBER, "observables.flux_monitors[].n_freqs": COUNT_WITH_FREQS}
ON_AXIS = "an oblique direction is matched to the mesh within it, and this wave runs along an axis"
LOSSLESS = "add_pinned_sheet: the sheet is lossless metal whatever this value is"
LISTENS = "this port has amplitude 0, so its pulse is never sent"
GUIDE_FACES = {"boundary.faces_declared": "these side walls remain PEC whether declared explicitly or inherited"}
GUIDE = {**GUIDE_FACES,
         "excitations.waveguide_ports[1].f0": LISTENS, "excitations.waveguide_ports[1].bandwidth": LISTENS}
REFINED = {**PULSE_GIVEN, "boundary.legacy": NO_ABSORBER,
           "refinement.validation": "it decides which checks come before the run, not what is solved"}
WAVE = {"excitations.tfsf.direction_tol_deg": ON_AXIS, "excitations.tfsf.max_component": ON_AXIS,
        "pinned_sheets[].sigma_bulk": LOSSLESS, "pinned_sheets[].thickness": LOSSLESS}
FLOQUET = {"excitations.floquet_ports[].n_freqs": "the run returns fields without a Floquet spectrum",
           "excitations.floquet_ports[].scan_phi": "azimuth is unused at normal incidence"}
FEED_SCENES = {wave: WAVE, cell: FLOQUET, coax: {}, driven_guide: GUIDE}
RUN_SCENES = {
    bodies: {**PULSE_GIVEN, "thin_conductors[].shape.params.corner_hi[2]":
             "a sheet of up to one cell takes the node plane nearest its middle, and one cell more is a tie"},
    monitors: MONITORS,
}
GRADED_SCENES = {
    graded_bodies: {**PULSE_GIVEN, "domain.extent[2]":
                    "with snap='declared' the z profile sets the solved height and no probe uses the declared height"},
    graded_monitors: {**MONITORS, "solver.interface_eps": "the box holds one medium, so it has no interface"},
}


class Consumer(NamedTuple):
    """``scenes`` maps each scene to the reasons that hold in it alone, ``unread`` holds the reasons for all of them."""
    read: Callable[..., Any]
    scenes: dict
    unread: dict[str, str] = {}
    marks: tuple = ()


CONSUMERS = {
    "run": Consumer(_measured(lambda sim: sim.run(n_steps=STEPS)), RUN_SCENES, NOT_READ_BY_A_RUN),
    "forward": Consumer(_measured(lambda sim: sim.forward(n_steps=STEPS)), RUN_SCENES, NOT_READ_BY_A_RUN,
                        (pytest.mark.slow,)),
    "run_graded": Consumer(_measured(lambda sim: sim.run(n_steps=STEPS)), GRADED_SCENES, NOT_READ_BY_A_RUN,
                           (pytest.mark.slow,)),
    "forward_graded": Consumer(_measured(lambda sim: sim.forward(n_steps=STEPS)), GRADED_SCENES, NOT_READ_BY_A_RUN,
                               (pytest.mark.slow,)),
    "run_feeds": Consumer(_measured(lambda sim: sim.run(n_steps=_steps(sim))),
                          {**FEED_SCENES, refined: REFINED}, NOT_READ_BY_A_RUN,
                          (pytest.mark.slow,)),
    "forward_feeds": Consumer(_measured(lambda sim: sim.forward(
                                  n_steps=_steps(sim), port_s11_freqs=FREQS if sim._coaxial_ports else None)),
                              FEED_SCENES, NOT_READ_BY_A_RUN,
                              (pytest.mark.slow,)),
    "openems": Consumer(_script("emit_openems_script"), {
        board: {},
        microstrip: {"geometry[0].shape.params.corner_hi[0]": BOARD_EDGE,
                     "geometry[0].shape.params.corner_hi[1]": BOARD_EDGE}},
        {"domain.freq_max": "the ports' pulses and dx= are given; the script takes its band from the pulses"}),
    "meep": Consumer(_script("emit_meep_script"), {cavity: {
        "boundary.legacy.cpml_kappa_max": NO_ABSORBER,
        "*.allow_in_absorber": "every script says that the flag only admits an entry and changes no field",
        "observables.flux_monitors[].n_freqs": COUNT_WITH_FREQS,
        "observables.flux_monitors[].dft_window_alpha": "only the rect window is exported, and it has no taper"}}),
    "cst": Consumer(_script("emit_cst_script"), {guide: GUIDE_FACES, dipole: {}, board: {}}),
    "hfss": Consumer(_script("emit_hfss_script"), {guide: GUIDE_FACES, dipole: {}, board: {}}),
    "sdf": Consumer(lambda document, sim, folder: export_geometry_sdf(sim, resolution=.5e-3), {bodies: {}}, {
        "domain.freq_max": SHAPES_ONLY, "mesh": "the field has its own resolution", "solver": SHAPES_ONLY,
        "boundary": "a wall matters only to a shape that ends at it", "materials": SHAPES_ONLY,
        "geometry[].material_name": SHAPES_ONLY, "thin_conductors[].sigma_bulk": SHAPES_ONLY,
        "thin_conductors[].thickness": SHAPES_ONLY, "thin_conductors[].eps_r": SHAPES_ONLY,
        "excitations": SHAPES_ONLY, "observables": SHAPES_ONLY}),
    **{kind: Consumer(_record(kind), {bodies: {}, monitors: {}}) for kind in RECORDS},
}


def flat(value, path=""):
    """Yield every number, text and array of an output as ``(path, bytes)``."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from flat(item, f"{path}.{key}")
    elif hasattr(value, "_fields"):
        yield from flat(value._asdict(), path)
    elif dataclasses.is_dataclass(value):
        yield from flat({field.name: getattr(value, field.name) for field in dataclasses.fields(value)}, path)
    elif isinstance(value, (list, tuple)):
        yield from flat(dict(enumerate(value)), path)
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        array = np.asarray(value)
        yield path, (array.shape, array.tobytes())
    elif value is None or isinstance(value, (str, bool, int, float, complex)):
        yield path, repr(value)


def kind_of(path):
    """Normalize indices only for looking up documented non-uses."""
    return re.sub(r"\[\d+\]", "[]", re.sub(r"spec\.[xyz]\.(lo|hi)", "spec", path))


def names_of(path):
    """What ``unread`` may call a leaf."""
    return path, kind_of(path), re.sub(r"\[\d+\](?=\.)", "[]", path), f"*.{path.rsplit('.', 1)[-1]}"


def reason_for(path, unread):
    return next((why for name, why in unread.items()
                 if any(n == name or n.startswith((f"{name}.", f"{name}[")) for n in names_of(path))), None)


def words_for(path, document):
    """What a message may call the entry: its key, its place in the design, its shape, its material or its new value."""
    keys = re.findall(r"[a-z_A-Z0-9]+", path)
    words = {path, [key for key in keys if not key.isdigit()][-1]}
    if path.startswith(("excitations.", "observables.")) and "]" in path:
        words.add(path[:path.index("]") + 1])
    if path.endswith(".excite"):
        words.add("no excited port")
    if path.startswith("excitations.coaxial_ports["):
        words.add("add_coaxial_port()")
    if path.startswith("boundary.spec.") and keys[-1] in ("lo", "hi"):
        words = {path, "_".join(keys[-2:]), "on all six faces"}
    if path.endswith(".material_name"):
        words.add(str(dict(leaves(document))[path]))
    if path.startswith("excitations.waveguide_ports[") and path.endswith(".mode_type"):
        port = document["excitations"]["waveguide_ports"][int(keys[2])]
        m, n = port["mode"]
        words.add(f"{port['mode_type']}{m}{n}")
        if port["mode_type"] == "TM":
            words.add(f"TM modes require m >= 1 and n >= 1, got ({m}, {n})")
    if path.startswith(("geometry[", "thin_conductors[")):
        if ".shape." in path:
            words.add(f"{keys[0]}[{keys[1]}].shape")
        entry = document[keys[0]][int(keys[1])]
        words |= {f"{keys[0]}[{keys[1]}]", entry["shape"]["kind"], repr(entry.get("material_name", ""))}
    words |= {"solver.precision": {"float16"}, "solver.snap": {"realized"}}.get(path, set())
    return {word.lower().strip() for word in words if word.strip()}


def names_input(refusal, path, document):
    text = str(refusal).lower()
    return any(re.search(rf"(?<![\w.]){re.escape(word)}(?!\w|\.\w|\[)", text)
               for word in words_for(path, document))


def outcome(consumer, document, folder):
    """Measure output or return the refusal. Preflight may echo even unused inputs."""
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        try:
            return dict(flat(consumer.read(document, simulation_from_design(document), folder)))
        except (ValueError, TypeError, NotImplementedError) as refusal:
            return refusal


def silent_inputs(consumer, unread, document, folder):
    first = outcome(consumer, document, folder)
    assert not isinstance(first, Exception), f"the scene itself is refused: {first}"
    assert first, "the scene gives no output"
    wrong = []
    for number, (path, _) in enumerate(leaves(document)):
        if number % CACHED == CACHED - 1:
            jax.clear_caches()
        try:
            changed = change_leaf(document, path)
        except Unmapped as exc:
            print(f"untested {path} ({exc})")
            continue
        place = folder / str(number)
        place.mkdir()
        output = outcome(consumer, changed, place)
        why = reason_for(path, unread)
        if isinstance(output, Exception):
            if not names_input(output, path, changed):
                wrong.append(f"{path}: refused without its name: {type(output).__name__}: {str(output)[:200]}")
        elif output != first:
            if why and set(names_of(path)[:3]) & set(unread):
                wrong.append(f"{path}: it moves the output, but `unread` says: {why}")
        elif why is None:
            wrong.append(f"{path}: another value gives the same output without refusal")
        else:
            print(f"documented non-use {path} ({why})")
    jax.clear_caches()
    return wrong


@pytest.mark.parametrize("name, scene", [
    pytest.param(name, scene, id=f"{name}-{number}", marks=consumer.marks)
    for name, consumer in CONSUMERS.items() for number, scene in enumerate(consumer.scenes)])
def test_every_input_reaches_the_output_or_is_named(name, scene, tmp_path):
    consumer = CONSUMERS[name]
    wrong = silent_inputs(consumer, consumer.unread | consumer.scenes[scene], design_to_dict(scene()), tmp_path)
    assert not wrong, "\n".join([f"{name} drops or misnames {len(wrong)} input(s):", *wrong])


@pytest.mark.parametrize("setting, value", [("n_freqs", 3), ("freqs", FREQS), ("scan_phi", 30.)])
def test_floquet_names_unused_setting(setting, value):
    with pytest.warns(ConfigurationWarning, match=rf"\b{setting}="):
        cell(**{"n_freqs": 50, setting: value})


def test_full_slab_refuses_unused_tau():
    with pytest.raises(RfxUnsupported, match="tau"):
        refined(tau=.7).run(n_steps=1)


def test_refinement_refusal_names_the_magnetic_wall():
    document = change_leaf(design_to_dict(refined()), "boundary.spec.y.hi")
    with pytest.raises(RfxUnsupported, match=r"\by_hi\b"):
        simulation_from_design(document).run(n_steps=1)


def test_refusal_names_the_requested_mode():
    path = "excitations.waveguide_ports[0].mode_type"
    doc = change_leaf(design_to_dict(driven_guide()), path)
    assert names_input(ValueError("TM modes require m >= 1 and n >= 1, got (1, 0)"), path, doc)
    assert not names_input(ValueError("TM modes require m >= 1 and n >= 1, got (0, 1)"), path, doc)
    assert not names_input(ValueError("TM mode unavailable"), path, doc)


def test_refusal_names_the_wall():
    path = "boundary.spec.y.hi"
    assert names_input(ValueError("requires PEC on y_hi"), path, {})
    assert not names_input(ValueError("within tolerance"), path, {})
    assert not names_input(ValueError("boundary.spec.x.hi is invalid"), path, {})
    assert not names_input(ValueError("excitations.waveguide_ports[0].direction invalid"),
                           "excitations.waveguide_ports[0].bandwidth", {})
    field = "excitations.waveguide_ports[0].bandwidth"
    assert names_input(ValueError("invalid bandwidth"), field, {})
    assert names_input(ValueError(f"{field} invalid"), field, {})
    assert not names_input(ValueError("excitations.waveguide_ports[1].bandwidth invalid"), field, {})


def test_a_dropped_input_is_found(tmp_path):
    """The check itself: a consumer that reads only the first probe is caught at other inputs."""
    consumer = Consumer(lambda document, sim, folder: {"x": document["observables"]["probes"][0]["position"]}, {})
    wrong = silent_inputs(consumer, {}, design_to_dict(monitors()), tmp_path)
    assert any(line.startswith("domain.extent") for line in wrong)
    assert any(line.startswith("excitations.lumped_ports[") for line in wrong)


def test_preflight_echo_cannot_replace_a_material_response(tmp_path, capsys):
    def probe(document, sim, folder):
        warnings.warn(f"eps_r={document['materials']['lossy']['eps_r']}", ConfigurationWarning)
        return {"x": document["observables"]["probes"][0]["position"]}

    consumer = Consumer(probe, {})
    wrong = silent_inputs(consumer, {}, design_to_dict(bodies()), tmp_path)
    assert any(line.startswith("materials.lossy.eps_r:") for line in wrong)
    assert "untested mesh.dx_profile" in capsys.readouterr().out


@pytest.mark.parametrize("options", [{}, {"boundary": "cpml"}], ids=["default", "cpml"])
def test_plane_wave_names_implicit_sides_on_both_meshes(options):
    """Changing just the mesh must never change the slab's side faces."""
    code, operator = "tfsf_transverse_periodic", "periodic"
    for mesh in ({}, {"dz_profile": np.full(10, .001)}):
        sim = Simulation(10e9, (.02, .01, .01), dx=.001, cpml_layers=2, **options, **mesh)
        sim.add_tfsf_source(f0=5e9, margin=1)
        for model in (sim, simulation_from_design(design_to_dict(sim))):
            finding, = model.preflight(check_ntff=False).by_code(code)
            assert finding.severity == "warning" and operator in str(finding)
            assert all(face in str(finding) for face in ("y_lo", "y_hi", "z_lo", "z_hi"))
    explicit = Simulation(10e9, (.02, .01, .01), dx=.001, cpml_layers=2,
                          boundary=BoundarySpec.uniform("cpml"), dz_profile=np.full(10, .001))
    explicit.add_tfsf_source(f0=5e9, margin=1)
    assert not explicit.preflight(check_ntff=False).by_code("tfsf_transverse_periodic")
