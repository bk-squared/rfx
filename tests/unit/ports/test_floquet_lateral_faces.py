"""Declared Floquet lateral faces; synthetic 15 x 15 x 60 mm vacuum cell."""
import jax
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.sources.sources import GaussianPulse

def scene(boundary=None):
    kwargs = {} if boundary is None else {"boundary": boundary}
    return Simulation(freq_max=10e9, domain=(.015, .015, .060), dx=.0015,
                      cpml_layers=8, **kwargs)


def port(sim, axis="z"):
    sim.add_floquet_port(.015, axis=axis, f0=10e9,
                         freqs=np.array([10e9]), name="lateral")


def declared(kind, placement):
    """Boundary requires symmetric periodic pairs, so another nonperiodic token on the companion face exercises the named low/high face."""
    companion = "pmc" if kind == "cpml" else "cpml"
    if placement == "x_lo":
        return BoundarySpec(x=Boundary(kind, companion), y="periodic", z="cpml")
    if placement == "y_hi":
        return BoundarySpec(x="periodic", y=Boundary(companion, kind), z="cpml")
    return BoundarySpec(x=kind, y=kind, z="cpml")


def invoke(sim, entry):
    if entry == "preflight":
        return sim.preflight()
    if entry == "descriptor":
        return sim.boundary_model()
    method = "forward" if entry == "forward" else "run"
    return getattr(sim, method)(n_steps=2, **({"skip_preflight": True}
                                            if entry == "run_skip" else {}))


@pytest.mark.parametrize("kind", ["pec", "pmc", "cpml"])
@pytest.mark.parametrize("placement", ["x_lo", "y_hi", "all"])
@pytest.mark.parametrize("order", ["boundary_first", "port_first", "changed"])
@pytest.mark.parametrize("entry", ["run", "run_skip", "forward", "preflight", "descriptor"])
def test_refuses_before_stepping(kind, placement, order, entry, monkeypatch):
    def stepped(*args, **kwargs):
        pytest.fail("stepping reached with a nonperiodic Floquet lateral face")

    monkeypatch.setattr("rfx.stepping.uniform.make_uniform_step", stepped)
    spec = declared(kind, placement)
    sim = scene(spec if order == "boundary_first" else
                BoundarySpec(x="periodic", y="periodic", z="cpml")
                if order == "changed" else None)
    with pytest.raises(ValueError) as error:
        port(sim)
        if order != "boundary_first":
            sim._boundary_spec = spec
        invoke(sim, entry)
    message = str(error.value)
    assert "axis='z'" in message
    faces = ("x_lo", "x_hi", "y_lo", "y_hi") if placement == "all" else (placement,)
    for face in faces:
        assert f"{face}={kind!r}" in message
    assert "Declare periodic on x and y, or omit those faces" in message
    assert "a Floquet port's modes need periodic lateral faces" in message


def explicit_plane(z_faces):
    """The same launch and probe with periodic sides declared and one field source on every node."""
    sim = scene(BoundarySpec(x="periodic", y="periodic", z=z_faces))
    pulse = GaussianPulse(f0=10e9, bandwidth=.5, amplitude=1.)
    for i in range(10):
        for j in range(10):
            sim.add_source((i * .0015, j * .0015, .015), "ex", waveform=pulse, amplitude_kind="field")
    sim.add_probe((.0075, .0075, .036), component="ex")
    return np.asarray(sim.run(n_steps=64).time_series)


def assert_same_wave(trace, z_faces):
    expected = explicit_plane(z_faces)
    assert np.max(np.abs(expected)) > 0
    np.testing.assert_allclose(trace, expected, rtol=0, atol=1e-6 * float(np.max(np.abs(expected))))


@pytest.mark.parametrize("row", ["periodic", "default", "z_pec", "cpml", "upml"])
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_the_port_drives_its_periodic_plane(row, entry):
    with jax.enable_x64(False):
        sim = scene(None if row == "default" else row if row in ("cpml", "upml") else
                    BoundarySpec(x="periodic", y="periodic",
                                 z="pec" if row == "z_pec" else "cpml"))
        port(sim)
        sim.add_probe((.0075, .0075, .036), component="ex")
        sim.preflight()
        result = getattr(sim, entry)(n_steps=64)
        trace = np.asarray(result.time_series)
        assert trace.shape == (64, 1)
        assert trace.dtype == np.float32
        assert_same_wave(trace, {"z_pec": "pec", "upml": "upml"}.get(row, "cpml"))


@pytest.mark.parametrize("axis,transverse", [("x", "yz"), ("y", "xz"), ("z", "xy")])
@pytest.mark.parametrize("kind", ["pec", "pmc", "cpml", "upml"])
def test_all_normals_and_nonperiodic_tokens(axis, transverse, kind):
    spec = BoundarySpec(**{a: kind if a in transverse else "pec" for a in "xyz"})
    with pytest.raises(ValueError) as error:
        port(scene(spec), axis)
    assert f"axis={axis!r}" in str(error.value)
    for a in transverse:
        for side in ("lo", "hi"):
            assert f"{a}_{side}={kind!r}" in str(error.value)


@pytest.mark.parametrize("order", ["boundary_first", "port_first"])
def test_scalar_wall_is_refused(order):
    sim = scene("pec" if order == "boundary_first" else None)
    with pytest.raises(ValueError, match="x_lo='pec'"):
        port(sim)
        if order == "port_first":
            sim._boundary_spec = BoundarySpec.uniform("pec")
        sim.preflight()


def test_scalar_pmc_is_refused_by_constructor():
    with pytest.raises(ValueError, match="boundary must be 'pec', 'cpml', or 'upml', got 'pmc'"):
        scene("pmc")


@pytest.mark.parametrize("boundary", [None, "cpml", "upml"], ids=["default", "cpml", "upml"])
def test_scalar_absorber_design_round_trip_preserves_probe_bits(boundary):
    import json
    from rfx.interop import design_to_dict, simulation_from_design

    with jax.enable_x64(False):
        sim = scene(boundary)
        port(sim)
        sim.add_probe((.0075, .0075, .036), component="ex")
        before = np.asarray(sim.run(n_steps=64).time_series)
        restored = simulation_from_design(json.loads(json.dumps(design_to_dict(sim))))
        assert restored._periodic_axes == "xy"
        after = np.asarray(restored.run(n_steps=64).time_series)
        assert before.dtype == after.dtype == np.float32
        assert before.shape == after.shape == (64, 1)
        assert_same_wave(before, boundary or "cpml")
        np.testing.assert_array_equal(after.view(np.uint32), before.view(np.uint32))


@pytest.mark.parametrize("initial", [None, "cpml", "upml"])
@pytest.mark.parametrize("before_port", [False, True])
def test_equal_cpml_replacement_is_a_new_declaration(initial, before_port):
    sim = scene(initial)
    if before_port:
        sim._boundary_spec = BoundarySpec.uniform("cpml")
        with pytest.raises(ValueError, match="x_lo='cpml'"):
            port(sim)
        return
    port(sim)
    sim._boundary_spec = BoundarySpec.uniform("cpml")
    with pytest.raises(ValueError, match="x_lo='cpml'"):
        sim.preflight()


def test_registration_refusal_does_not_autofill_or_append():
    sim = scene("pec")
    with pytest.raises(ValueError, match="x_lo='pec'"):
        port(sim)
    assert sim._periodic_axes == ""
    assert sim._floquet_ports == []


def test_periodic_axes_conflict_uses_same_message_family():
    sim = scene(BoundarySpec(x="periodic", y="cpml", z="cpml"))
    with pytest.raises(ValueError, match="axis='z'.*y_lo='cpml'.*periodic_axes='x'"):
        port(sim)


def test_graded_registration_refusal_precedes_lateral_rule():
    sim = Simulation(freq_max=10e9, domain=(.015, .015, .060), dx=.0015,
                     dz_profile=np.array([.001] * 20 + [.002] * 20), boundary="pec")
    with pytest.raises(ValueError, match="Floquet ports do not support non-uniform z mesh"):
        port(sim)


def test_rebuild_checks_before_omitted_boundary_is_recreated():
    from rfx.boundaries.serialization import constructor_boundary
    sim = scene()
    port(sim)
    sim._boundary_spec = BoundarySpec.uniform("cpml")
    with pytest.raises(ValueError, match="x_lo='cpml'"):
        constructor_boundary(sim)


@pytest.mark.parametrize("kind", ["cpml", "upml"])
def test_scalar_absorber_rebuild_preserves_shorthand(kind):
    from rfx.boundaries.serialization import constructor_boundary
    sim = scene(kind)
    port(sim)
    rebuilt = scene(constructor_boundary(sim))
    port(rebuilt)
    assert rebuilt._periodic_axes == "xy"


@pytest.mark.parametrize("kind", ["pec", "pmc", "cpml", "upml"])
def test_dict_faces_are_explicit(kind):
    with pytest.raises(ValueError, match=f"x_lo='{kind}'"):
        port(scene({"x": kind, "y": kind, "z": "pec"}))


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("kind", ["cpml", "upml"])
def test_scalar_provenance_survives_deepcopy(kind, registered):
    from copy import deepcopy
    sim = scene(kind)
    if registered:
        port(sim)
    cloned = deepcopy(sim)
    if not registered:
        port(cloned)
    cloned.preflight()
    cloned._boundary_spec = BoundarySpec.uniform(kind)
    with pytest.raises(ValueError, match=f"x_lo='{kind}'"):
        cloned.preflight()
