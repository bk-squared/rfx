"""Addendum 5c admissions and provenance, without a field update."""
import rfx.stepping.uniform_loop as uniform_loop
import gc
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.features import WaveguideBoundaryWarning
from rfx.boundaries.tfsf import UnjudgedTFSFInvarianceWarning
from tests.contracts.test_tfsf_boundary_admission import plane
from tests.contracts.test_waveguide_boundary_admission import guide


class Admitted(Exception):
    pass


@pytest.fixture(autouse=True)
def no_field_updates(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("admission judge reached a field scan")
    monkeypatch.setattr(jax.lax, "scan", forbidden)
    yield
    gc.collect()


def stop_kernel(monkeypatch, *, periodic=None):
    import rfx.simulation as kernel

    def stop(*args, **kwargs):
        if periodic is not None:
            assert args[0].periodic == periodic
        raise Admitted

    monkeypatch.setattr(uniform_loop, "make_core_step", stop)


@pytest.mark.parametrize("skip", [False, True])
def test_declared_walls_refuse_a_finite_box(skip):
    with pytest.raises(ValueError, match="y_lo='pmc'.*z_hi='pec'"):
        plane(finite=True, boundary={"x": "cpml", "y": "pmc", "z": "pec"}).run(
            n_steps=1, skip_preflight=skip)


@pytest.mark.parametrize("skip", [False, True])
def test_declared_invariant_walls_refuse_the_legacy_wrap(skip):
    with pytest.raises(ValueError, match="y_lo='pmc'.*y_hi='pmc'.*z_lo='pec'.*z_hi='pec'"):
        plane(boundary={"x": "cpml", "y": "pmc", "z": "pec"}).run(
            n_steps=1, skip_preflight=skip)


@pytest.mark.parametrize("skip", [False, True])
def test_localized_updates_are_not_invariant(skip):
    """Two series elements use a localized ADE update, not conductivity folding."""
    sim = plane()
    sim.add_lumped_rlc((.01, .005, .005), component="ez", R=50., C=1e-12)
    with pytest.raises(ValueError, match=r"y_lo, y_hi: _lumped_rlc"):
        sim.run(n_steps=1, skip_preflight=skip)


def test_point_source_keeps_its_existing_registration_fence():
    sim = plane()
    with pytest.raises(ValueError, match="A TF/SF plane wave is not supported together with a lumped or wire port"):
        sim.add_port((.01, .005, .005), component="ez", impedance=0)


@pytest.mark.parametrize("skip", [False, True])
def test_propagation_axis_wall_keeps_main_admission(skip, monkeypatch):
    sim = plane(boundary={"x": {"lo": "cpml", "hi": "pec"}, "y": "periodic", "z": "periodic"})
    stop_kernel(monkeypatch, periodic=(False, True, True))
    with pytest.raises(Admitted):
        sim.run(n_steps=1, skip_preflight=skip)


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("slot", [False, True])
def test_only_the_duplicated_end_edge_is_exempt(skip, slot, monkeypatch):
    sim = plane(snap="declared")
    ranges = [(-1., .004), (.006, 1.)] if slot else [(-1., 1.)]
    for lo, hi in ranges:
        sim.add_thin_conductor(Box((.014, lo, -1.), (.014, hi, 1.)), sigma_bulk=5.8e7)
    stop_kernel(monkeypatch)
    if slot:
        with pytest.raises(ValueError, match=r"y_lo, y_hi.*pec_edge_masks"):
            sim.run(n_steps=1, skip_preflight=skip)
    else:
        with pytest.raises(Admitted):
            sim.run(n_steps=1, skip_preflight=skip)


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("transform", ["jit", "jit_grad", "vmap"])
@pytest.mark.parametrize("finite", [False, True])
def test_traced_override_is_admitted_with_unjudged_finding(skip, transform, finite, monkeypatch):
    sim = plane(finite=finite)
    shape = sim._build_grid().shape
    x_lo, x_hi = sim.tfsf_box_indices()["x"]
    stop_kernel(monkeypatch)

    def loss(value):
        override = jnp.ones(shape).at[x_lo + 2:x_hi - 1, :, :].set(value)
        result = sim.forward(n_steps=1, eps_override=override,
                             skip_preflight=skip)
        return jnp.sum(result.time_series)

    fn = jax.jit(jax.grad(loss)) if transform == "jit_grad" else getattr(jax, transform)(loss)
    argument = jnp.array([2.]) if transform == "vmap" else jnp.array(2.)
    with pytest.warns(UnjudgedTFSFInvarianceWarning, match="invariance was not judged"):
        with pytest.raises(Admitted):
            fn(argument)



@pytest.mark.parametrize("skip", [False, True])
def test_concrete_override_replaces_finite_base_for_admission(skip, monkeypatch):
    sim = plane(finite=True)
    x_lo, x_hi = sim.tfsf_box_indices()["x"]
    override = jnp.ones(sim._build_grid().shape).at[x_lo + 2:x_hi - 1, :, :].set(2.)
    stop_kernel(monkeypatch, periodic=(False, True, True))
    with pytest.raises(Admitted):
        sim.forward(n_steps=1, eps_override=override,
                    skip_preflight=skip)


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("component", ["sigma", "mu_r"])
def test_override_does_not_hide_an_unoverridden_material(skip, component):
    sim = plane(finite=True)
    sim.add_material("other", eps_r=2.5, **{component: 2.})
    sim._geometry.clear()
    sim.add(Box((.008, .003, .003), (.012, .007, .007)), material="other")
    shape = sim._build_grid().shape

    @jax.jit
    def solve(value):
        return sim.forward(n_steps=1, eps_override=jnp.ones(shape) * value,
                           skip_preflight=skip).time_series

    with pytest.raises(ValueError, match="TF/SF y_lo, y_hi: .*" + component):
        solve(jnp.array(2.))


def test_default_provenance_survives_convergence_factory(monkeypatch):
    import rfx.convergence as convergence

    def build(sim_factory, **kwargs):
        return sim_factory(.001)

    monkeypatch.setattr(convergence, "convergence_study", build)
    rebuilt = convergence.quick_convergence(guide(), dx_factors=[1.], n_steps=1)
    assert rebuilt._boundary_explicit is False
    assert tuple(f.kind.value for f in rebuilt._build_grid().boundary_depths) == (
        "ABSORBER", "ABSORBER", "PEC", "PEC", "PEC", "PEC")


def test_default_provenance_survives_waveguide_reference_factory(monkeypatch):
    import rfx.sparams.waveguide as waveguide
    original = waveguide._empty_waveguide_reference

    def capture(sim):
        rebuilt = original(sim)
        assert rebuilt._boundary_explicit is False
        assert rebuilt._boundary == "cpml"
        raise Admitted

    monkeypatch.setattr(waveguide, "_empty_waveguide_reference", capture)
    sim = guide(dz_profile=np.full(10, .001))
    sim.add_waveguide_port(.03, direction="-x", f0=8e9, probe_offset=2, ref_offset=1)
    with pytest.raises(Admitted):
        waveguide._empty_waveguide_reference(sim)
    with pytest.raises(ValueError, match="graded mesh keeps absorbers"):
        sim.compute_waveguide_s_matrix(n_steps=8, normalize=True)


def test_realized_kind_agrees_with_default_grid_record():
    from rfx.boundaries.model import realize
    sim = guide()
    actual = realize(sim.boundary_model(), sim._build_grid())
    assert tuple(face.kind.value for face in actual.faces) == (
        "ABSORBER", "ABSORBER", "PEC", "PEC", "PEC", "PEC")


def test_nonuniform_without_stored_kinds_keeps_declared_wall_kinds():
    from rfx.boundaries.model import realize
    sim = Simulation(freq_max=10e9, domain=(.04, .02, .01), dx=.001,
                     cpml_layers=4, dz_profile=np.full(10, .001),
                     boundary={"x": "cpml", "y": "pmc", "z": "pec"})
    actual = realize(sim.boundary_model(), sim._build_nonuniform_grid())
    assert tuple(face.kind.value for face in actual.faces) == (
        "ABSORBER", "ABSORBER", "PMC", "PMC", "PEC", "PEC")


def test_guide_relabel_does_not_relabel_the_floquet_declaration():
    from rfx.boundaries.model import realize
    sim = Simulation(freq_max=20e9, domain=(.024, .020, .016), dx=.001,
                     cpml_layers=8, boundary="cpml")
    sim.add_floquet_port(.003, freqs=np.array([10e9]), f0=10e9)
    grid = sim._build_grid()
    assert tuple(face.kind.value for face in grid.boundary_depths) == (
        "PERIODIC", "PERIODIC", "PERIODIC", "PERIODIC", "ABSORBER", "ABSORBER")
    actual = realize(sim.boundary_model(), grid)
    assert tuple(face.kind.value for face in actual.faces) == (
        "ABSORBER", "ABSORBER", "ABSORBER", "ABSORBER", "ABSORBER", "ABSORBER")
    assert actual.periods == ()


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("marker", [None, False])
def test_main_document_without_provenance_keeps_its_realized_walls(skip, marker, monkeypatch):
    from rfx.interop import design_to_dict, simulation_from_design
    document = design_to_dict(guide(boundary="cpml"))
    document["boundary"].pop("faces_declared", None)
    assert document["boundary"] == {
        "spec": {a: {"lo": "cpml", "hi": "cpml"} for a in "xyz"},
        "legacy": {"boundary": "cpml", "cpml_layers": 4, "cpml_kappa_max": 1.,
                   "pec_faces": [], "periodic_axes": ""}}
    saved = {**document, "boundary": dict(document["boundary"])}
    if marker is False:
        saved["boundary"]["faces_declared"] = False
    rebuilt = simulation_from_design(saved)
    assert design_to_dict(rebuilt) == document
    assert rebuilt._build_grid().shape == (49, 21, 11)
    stop_kernel(monkeypatch)
    with pytest.raises(Admitted):
        rebuilt.run(n_steps=1, skip_preflight=skip)


def test_default_export_does_not_extend_the_frozen_schema():
    from rfx.interop import design_to_dict
    sim = Simulation(freq_max=10e9, domain=(.04, .02, .01), dx=.001, cpml_layers=4)
    boundary = design_to_dict(sim)["boundary"]
    assert set(boundary) == {"spec", "legacy"}
    assert boundary["spec"] == {a: {"lo": "cpml", "hi": "cpml"} for a in "xyz"}


def test_warning_names_the_user_helper_frame(monkeypatch):
    from pathlib import Path
    from tests.contracts import boundary_warning_helper
    stop_kernel(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(Admitted):
            boundary_warning_helper.run(guide())
    default = [w for w in caught if issubclass(w.category, WaveguideBoundaryWarning)]
    assert len(default) == 1
    assert Path(default[0].filename).name == "boundary_warning_helper.py"
    assert default[0].lineno == 5


@pytest.mark.parametrize("skip", [False, True])
def test_nonuniform_explicit_absorbers_refused_without_default_warning(skip, monkeypatch):
    """Addendum 5f refuses explicit transverse absorbers before any field scan."""
    import rfx.runners.nonuniform as kernel
    sim = guide("cpml", dz_profile=np.full(10, .001))
    reached = []
    def stop(*args, **kwargs):
        reached.append(True)
        raise AssertionError("guide refusal must precede the nonuniform runner")
    monkeypatch.setattr(kernel, "run_nonuniform", stop)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as error:
            sim.run(n_steps=1, skip_preflight=skip)
    assert str(error.value) == (
        "run dispatch: full-aperture waveguide requires PEC on y_hi, y_lo, z_hi, z_lo; "
        "declare boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'} (absorber on the port axis).")
    assert reached == []
    assert not any(issubclass(w.category, WaveguideBoundaryWarning) for w in caught)


@pytest.mark.parametrize("method", ["run", "forward", "compute_waveguide_s_matrix"])
@pytest.mark.parametrize("graded", [False, True])
def test_saved_guide_refuses_the_same_open_wall(method, graded):
    import json
    from rfx import RfxRefusal
    from rfx.boundaries.spec import Boundary, BoundarySpec
    from rfx.interop import design_to_json, simulation_from_design

    mesh = {"dz_profile": np.full(10, .001)} if graded else {}
    original = guide(BoundarySpec(x="cpml", y=Boundary("cpml", "pec"), z="pec"), **mesh)
    if method == "compute_waveguide_s_matrix":
        original.add_waveguide_port(.03, direction="-x", f0=8e9, probe_offset=2, ref_offset=1)
    rebuilt = simulation_from_design(json.loads(design_to_json(original)))
    for model in (original, rebuilt):
        with pytest.raises(RfxRefusal, match="full-aperture waveguide requires PEC on y_lo;"):
            getattr(model, method)(n_steps=2)


def test_saved_guide_keeps_declared_pec_walls_distinct_from_defaults():
    from rfx import RfxRefusal
    from rfx.interop import design_to_dict, simulation_from_design
    from tests._scene_changes import change_leaf

    document = design_to_dict(guide({"x": "cpml", "y": "pec", "z": "pec"}))
    document = change_leaf(document, "boundary.spec.y.lo")
    with pytest.raises(RfxRefusal, match="full-aperture waveguide requires PEC on y_lo;"):
        simulation_from_design(document).run(n_steps=1)


@pytest.mark.parametrize("declared", [False, True])
def test_wave_added_after_load_keeps_boundary_shorthand(declared):
    from rfx.boundaries.depths import Kind, simulation_face_depths
    from rfx.boundaries.spec import BoundarySpec
    from rfx.interop import design_to_dict, simulation_from_design

    sim = Simulation(10e9, (.02, .01, .01), dx=.001, cpml_layers=2, dz_profile=np.full(10, .001),
                     boundary=BoundarySpec.uniform("cpml") if declared else "cpml")
    rebuilt = simulation_from_design(design_to_dict(sim))
    rebuilt.add_tfsf_source(f0=5e9, margin=1)
    sides = {face.kind for face in simulation_face_depths(rebuilt) if face.name[0] in "yz"}
    assert sides == {Kind.ABSORBER if declared else Kind.PERIODIC}


def test_unmarked_pec_guide_stays_unmarked():
    from rfx.interop import design_to_dict, simulation_from_design

    document = design_to_dict(guide())
    assert "faces_declared" not in document["boundary"]
    assert design_to_dict(simulation_from_design(document)) == document
