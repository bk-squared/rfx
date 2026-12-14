"""Default and explicit S requests share admission before any time step.
Public registration refuses TFSF beside an impedance port."""
from dataclasses import replace
import warnings

import jax
import numpy as np
import pytest

from rfx import ForwardResult, GaussianPulse, Simulation
from rfx.errors import RfxUnsupported
from rfx.runners._admission import default_run_forms_s, s_drive_inventory
from tests.unit.sparams.test_mixed_port_sparam import _base_sim, _add_feed, _add_msl


KINDS = ("microstrip", "passive_microstrip", "waveguide", "Floquet", "TFSF", "coaxial")


def _scene(graded, kind, wire=True):
    """Floquet registration rejects graded z meshes."""
    sim, y = _base_sim(**({"dz_profile": np.full(9, 254e-6 / 3)} if graded else {}))
    if kind == "waveguide":
        sim.add_waveguide_port(.004, name="guide", f0=2.5e9)
    _add_feed(sim, y, extent=254e-6 if wire else 254e-6 / 3)
    if not wire:
        sim._ports[0] = replace(sim._ports[0], extent=None)
    if kind in ("microstrip", "passive_microstrip"):
        _add_msl(sim, y, name="strip", excite=kind == "microstrip")
    elif kind == "Floquet":
        source = Simulation(freq_max=5e9, domain=(.008, .003, .001), dx=.0001)
        source.add_floquet_port(.0005, name="plane", f0=2.5e9)
        sim._floquet_ports = source._floquet_ports
    elif kind == "TFSF":
        source = Simulation(freq_max=5e9, domain=(.008, .003, .001), dx=.0001)
        source.add_tfsf_source(f0=2.5e9, margin=1)
        sim._tfsf = source._tfsf
    elif kind == "coaxial":
        sim.add_coaxial_port((.002, y, 0.), "bottom")
    return sim


@pytest.fixture
def before_step(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("stepping started before S admission refused the declaration")
    monkeypatch.setattr(jax.lax, "scan", forbidden)
    monkeypatch.setattr(jax.lax, "while_loop", forbidden)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("wire", [False, True], ids=["lumped", "wire"])
@pytest.mark.parametrize("distributed", [False, True], ids=["single", "devices"])
@pytest.mark.parametrize("kind", KINDS)
def test_default_equals_explicit_before_step(before_step, graded, wire, distributed, kind):
    errors = []
    for explicit in (False, True):
        sim = _scene(graded, kind, wire)
        options = {"compute_s_params": True} if explicit else {}
        if distributed:
            options["devices"] = [jax.devices()[0]] * 2
        with pytest.raises((NotImplementedError, ValueError)) as caught:
            sim.run(n_steps=1, skip_preflight=True, **options)
        errors.append(caught.value)
    assert type(errors[0]) is type(errors[1])
    assert str(errors[0]) == str(errors[1])
    assert not hasattr(errors[0], "code")
    assert ("add_coaxial_port()" if kind == "coaxial" else "single result schema") in str(errors[0])


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("distributed", [False, True], ids=["single", "devices"])
@pytest.mark.parametrize("kind", ["microstrip", "passive_microstrip", "waveguide", "Floquet", "TFSF"])
def test_forward_family_check_before_step(before_step, graded, distributed, kind):
    sim = _scene(graded, kind)
    with pytest.raises(NotImplementedError, match="cannot be combined with specialized or non-port excitation families") as caught:
        sim.forward(n_steps=1, skip_preflight=True, port_s11_freqs=np.array([2.5e9]),
                    distributed=distributed, devices=[jax.devices()[0]] * 2 if distributed else None)
    message = str(caught.value)
    assert {"microstrip": "MSL ports use compute_msl_s_matrix()",
            "passive_microstrip": "MSL ports use compute_msl_s_matrix()",
            "waveguide": "add_waveguide_port(...) uses compute_waveguide_s_matrix()",
            "Floquet": "Floquet ports are experimental and have no forward S11 path",
            "TFSF": "TFSF is a plane-wave source, not a port"}[kind] in message
    assert "isolated drive" not in message


@pytest.mark.parametrize("waveguide", [True, False], ids=["waveguide", "impedance_only"])
def test_forward_two_drives_order(before_step, waveguide):
    sim = _scene(False, "waveguide")
    sim.add_port((.006, .0015, .0001), "ez", impedance=50., excite=True,
                 waveform=sim._ports[0].waveform)
    if not waveguide:
        sim._waveguide_ports.clear()
    error = NotImplementedError if waveguide else ValueError
    message = r"add_waveguide_port\(.*\) uses compute_waveguide_s_matrix" if waveguide else "isolated drive"
    with pytest.raises(error, match=message):
        sim.forward(n_steps=1, skip_preflight=True, port_s11_freqs=np.array([2.5e9]))


@pytest.mark.parametrize("kind", ["microstrip", "waveguide", "Floquet", "TFSF", "coaxial"])
def test_scan_inventory_before_step(before_step, kind):
    from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
    with pytest.raises(RfxUnsupported, match="foreign drives") as caught:
        compute_lumped_wire_s_matrix_via_scan(_scene(False, kind), np.array([2.5e9]),
                                             n_steps=1, skip_preflight=True)
    assert kind in str(caught.value)
    assert "run(compute_s_params=False)" in str(caught.value)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("amplitude", [1.0, 0.0], ids=["driven_guide", "passive_guide"])
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
def test_waveguide_microstrip_inventory_only_before_step(before_step, entry, amplitude, mesh):
    from tests.contracts.test_waveguide_mixed_admission import _guide
    sim = _guide(mesh + "-" + entry)
    sim._waveguide_ports[0] = replace(sim._waveguide_ports[0], amplitude=amplitude)
    sim.add_msl_port((.020, .010, .002), width=.004, height=.002,
                     direction="-x", name="strip", n_probe_offset=None,
                     n_probe_spacing=None, n_probes=3)
    with pytest.raises(ValueError, match="isolated drive") as caught:
        getattr(sim, entry)(n_steps=1, skip_preflight=True)
    assert ("waveguide guide" in str(caught.value)) is (amplitude != 0.0)
    assert "microstrip strip" in str(caught.value)
    assert "compute_mixed_s_matrix()" in str(caught.value)
    assert "run(compute_s_params=False)" in str(caught.value)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("case,uniform_s,graded_s", [
    ("lumped", True, True), ("wire", True, True),
    ("passive_lumped", True, False), ("passive_wire", False, False),
    ("receiver", True, True), ("two_lumped", True, False),
    ("two_wire", True, True), ("plain_source", False, False),
])
def test_default_prediction_matches_runner(graded, case, uniform_s, graded_s):
    sim = Simulation(freq_max=10e9, domain=(.009, .008, .008), dx=.001,
                     boundary="pec", **({"dz_profile": np.full(8, .001)} if graded else {}))
    wire = "wire" in case
    sim.add_port((.003, .004, .003), "ez", impedance=50.,
                 waveform=GaussianPulse(f0=5e9), excite=not case.startswith("passive"),
                 **({"extent": .002} if wire else {}))
    if case in ("receiver", "two_lumped", "two_wire"):
        sim.add_port((.006, .004, .003), "ez", impedance=50.,
                     waveform=GaussianPulse(f0=5e9), excite=case != "receiver",
                     **({"extent": .002} if wire else {}))
    if case == "plain_source":
        sim.add_source((.006, .004, .003), "ez")
    expected = graded_s if graded else uniform_s
    assert default_run_forms_s(sim) is expected
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sim.run(n_steps=12, skip_preflight=True)
    assert (result.s_params is not None) is expected


@pytest.mark.parametrize("kind", ["waveguide", "Floquet"])
def test_concrete_zero_is_passive_but_traced_amplitude_is_a_drive(kind):
    sim = _scene(False, kind)
    attr = "_waveguide_ports" if kind == "waveguide" else "_floquet_ports"
    entries = getattr(sim, attr)
    original = entries[0]
    entries[0] = replace(original, amplitude=0.0)
    assert s_drive_inventory(sim) == [("wire", "port 0 at (0.002, 0.0015, 0.0)")]
    def traced(amplitude):
        entries[0] = replace(original, amplitude=amplitude)
        assert [kind for kind, _ in s_drive_inventory(sim)] == ["wire", kind]
        return amplitude
    jax.make_jaxpr(traced)(0.0)
    entries[0] = original


def _periodic_wire_scene(graded):
    sim = Simulation(freq_max=10e9, domain=(.009, .008, .008), dx=.001,
                     boundary={"x": "periodic", "y": "pec", "z": "pec"},
                     **({"dz_profile": np.full(8, .001)} if graded else {}))
    sim.add_port((.003, .004, .003), "ez", extent=.002)
    return sim


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_periodic_wire_multi_device_default_equals_explicit_before_step(before_step, graded):
    errors = []
    for options in ({}, {"compute_s_params": True}):
        with pytest.raises((NotImplementedError, ValueError)) as caught:
            _periodic_wire_scene(graded).run(n_steps=1, skip_preflight=True,
                                             devices=[jax.devices()[0]] * 2, **options)
        errors.append(caught.value)
    assert type(errors[0]) is type(errors[1])
    assert str(errors[0]) == str(errors[1])
    assert "periodic" in str(errors[0])


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_periodic_wire_default_forms_the_explicit_s(graded):
    sim = _periodic_wire_scene(graded)
    assert default_run_forms_s(sim) is True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = sim.run(n_steps=60, skip_preflight=True)
        explicit = sim.run(n_steps=60, skip_preflight=True, compute_s_params=True)
    assert default.s_params is not None
    np.testing.assert_array_equal(np.asarray(default.s_params), np.asarray(explicit.s_params))


def _graded_lumped_scene(periodic, ports=1):
    sim = Simulation(freq_max=10e9, domain=(.009, .008, .008), dx=.001,
                     boundary={"x": "periodic" if periodic else "pec", "y": "pec", "z": "pec"},
                     dz_profile=np.full(8, .001))
    for position in ((.003, .004, .003), (.006, .004, .005))[:ports]:
        sim.add_port(position, "ez", waveform=GaussianPulse(f0=5e9))
    return sim


def test_periodic_graded_lumped_default_forms_the_explicit_s():
    sim = _graded_lumped_scene(True)
    assert default_run_forms_s(sim) is True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = sim.run(n_steps=60, skip_preflight=True)
        explicit = sim.run(n_steps=60, skip_preflight=True, compute_s_params=True)
    assert default.s_params is not None
    np.testing.assert_array_equal(np.asarray(default.s_params), np.asarray(explicit.s_params))


@pytest.mark.parametrize("periodic", [False, True], ids=["walls", "periodic"])
def test_graded_s_param_n_steps_alone_is_an_explicit_request(periodic):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        steps_only = _graded_lumped_scene(periodic, 2).run(n_steps=70, s_param_n_steps=70, skip_preflight=True)
        explicit = _graded_lumped_scene(periodic, 2).run(n_steps=70, compute_s_params=True, skip_preflight=True)
    assert np.shape(explicit.s_params) == (2, 2, 50)
    np.testing.assert_array_equal(np.asarray(steps_only.s_params), np.asarray(explicit.s_params))


def _periodic_lane_refused(kind):
    sim = Simulation(freq_max=10e9, domain=(.009, .008, .008), dx=.001,
                     boundary={"x": "periodic", "y": "pec", "z": "pec"},
                     **({"dx_profile": np.array([1.2, 1, .8, 1, 1, 1.2, 1, .8, 1]) * 1e-3}
                        if kind == "graded" else {}))
    sim.add_port((.003, .004, .003), "ez", extent=.002, waveform=GaussianPulse(f0=5e9))
    if kind == "subgridded":
        sim.add_refinement((.002, .006), ratio=2, validation="research")
    return sim


@pytest.mark.parametrize("kind,message", [
    ("graded", "Graded periodic axis 'x' requires a constant profile"),
    ("subgridded", "a periodic axis is not carried by the subgridded run() lane"),
])
def test_periodic_s_preflight_keeps_the_lane_refusal(before_step, kind, message):
    with pytest.raises(ValueError) as report:
        _periodic_lane_refused(kind).preflight_sparameters(calculator="run", strict=True)
    assert message in str(report.value)
    with pytest.raises((NotImplementedError, RfxUnsupported)) as caught:
        _periodic_lane_refused(kind).run(n_steps=1, compute_s_params=True, skip_preflight=True)
    assert message in str(caught.value)


@pytest.mark.parametrize("kind", KINDS)
def test_subgrid_explicit_family_refusal_before_step(before_step, kind):
    sim = _scene(False, kind)
    sim.add_refinement((.0002, .0006), ratio=2, validation="off")
    assert default_run_forms_s(sim) is False
    with pytest.raises((ValueError, NotImplementedError)) as caught:
        sim.run(n_steps=1, compute_s_params=True, skip_preflight=True)
    assert ("add_coaxial_port()" if kind == "coaxial" else "single result schema") in str(caught.value)


def test_coaxial_entries_are_drives():
    sim = _scene(False, "coaxial")
    assert s_drive_inventory(sim) == [
        ("wire", "port 0 at (0.002, 0.0015, 0.0)"),
        ("coaxial", "port 0 at (0.002, 0.0015, 0.0)"),
    ]


def test_microstrip_only_default_run_keeps_fields_without_impedance_s():
    sim, y = _base_sim()
    _add_msl(sim, y)
    result = sim.run(n_steps=1, skip_preflight=True)
    assert result.s_params is None
    assert result.time_series.shape[0] == 1


def test_ntff_sweep_lumped_port_matches_plain_run():
    from rfx.ntff_sweep import ntff_sweep
    freqs = np.array([4e9, 5e9])
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .016), dx=.001,
                     boundary="cpml", cpml_layers=4)
    sim.add_port((.008, .008, .008), "ez", impedance=50., excite=True,
                 waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_ntff_box((.004, .004, .004), (.012, .012, .012), freqs=freqs)
    plain = sim.run(n_steps=32, compute_s_params=False)
    default = sim.run(n_steps=32)
    assert plain.s_params is None
    assert default.s_params is not None
    faces = ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")
    arrays = faces + tuple("c_" + face for face in faces)
    for face in faces:
        assert np.any(np.asarray(getattr(plain.ntff_data, face)) != 0), face
    for name in arrays:
        expected = np.asarray(getattr(plain.ntff_data, name))
        actual = np.asarray(getattr(default.ntff_data, name))
        assert actual.shape == expected.shape, name
        assert np.max(np.abs(actual - expected)) == 0, name
    swept, returned_freqs = ntff_sweep(sim, freqs, run_kwargs={"n_steps": 32})
    np.testing.assert_array_equal(returned_freqs, freqs)
    for name in arrays:
        expected = np.asarray(getattr(plain.ntff_data, name))
        actual = np.asarray(getattr(swept, name))
        assert actual.shape == expected.shape, name
        assert np.max(np.abs(actual - expected)) == 0, name


@pytest.mark.parametrize("wire", [False, True], ids=["lumped", "wire"])
def test_graded_forward_default_mixed_drives_return_no_s(wire):
    sim = _scene(True, "microstrip", wire=wire)
    if wire:
        with pytest.warns(UserWarning, match="returning no S-parameters") as caught:
            result = sim.forward(n_steps=1, skip_preflight=True)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sim.forward(n_steps=1, skip_preflight=True)
    assert isinstance(result, ForwardResult)
    assert result.s_params is None
    assert not result.lumped_port_sparams
    assert not result.wire_port_sparams
    messages = [str(w.message) for w in caught]
    if wire:
        assert any("excited ports:" in message and "microstrip strip" in message
                   and "returning no S-parameters" in message for message in messages)
    else:
        assert not any("returning no S-parameters" in message for message in messages)


def test_graded_run_default_two_lumped_and_microstrip_returns_no_s():
    sim = _scene(True, "microstrip", wire=False)
    sim.add_port((.003, .0015, 0.), "ez", impedance=50., excite=True)
    with pytest.warns(UserWarning, match="returning no S-parameters"):
        result = sim.run(n_steps=1, skip_preflight=True)
    assert result.s_params is None
    assert not result.lumped_port_sparams
    assert not result.wire_port_sparams
