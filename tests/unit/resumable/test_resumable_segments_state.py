"""Complete state, chunk ownership, refusal, and recovery contracts."""

import dataclasses
import json
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx.resumable as rs
from rfx import _declarations
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.csg import Sphere
from rfx.materials.debye import DebyePole
from rfx.materials.library import MATERIAL_LIBRARY
from rfx.materials.lorentz import LorentzPoleMap, lorentz_pole
from rfx.resumable.digest import digest
from rfx.resumable.inventory import split, validate_owners
from rfx.resumable.storage import file_checksum
from rfx.stepping import prepared as stepping
from rfx.stepping import uniform_loop
from rfx.stepping.staging import capture_request, package_request

from . import observers
from .fixtures import (
    FREQUENCIES, TOTAL_STEPS, chain, model, ordinary_kwargs, parameterized_model,
    sheet_model, waveguide_model,
)


@pytest.mark.slow
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("lengths", [(1, 5, 7, 9, 15), (13, 13, 13), (1,) * TOTAL_STEPS])
def test_zero_control_and_boundary_chains(graded, entry, lengths):
    sim = model(graded=graded, driven=False)
    kwargs = ordinary_kwargs(entry)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, entry=entry, **kwargs)
    _, _, final = chain(prepared, lengths)
    for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
        np.testing.assert_array_equal(getattr(final.final_fields, name), 0)
    assert int(final.final_fields.step) == TOTAL_STEPS


@pytest.mark.slow
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("lengths", [(1, 5, 11, 7, 13), (1,) * TOTAL_STEPS])
def test_driven_cpml_streaming_owners(graded, entry, lengths):
    sim = model(graded=graded, wire=True, streaming=True)
    kwargs = ordinary_kwargs(entry, wire=True)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, entry=entry, **kwargs)
    continuation, chunks, final = chain(prepared, lengths)
    assert {"dft_planes", "flux_monitors", "ntff"} <= set(continuation.carry)
    assert "dft_time_records" not in continuation.carry
    assert "sparam_time_records" not in continuation.carry
    assert any("sparam_time_records" in c.records for c in chunks)
    assert any(np.any(np.asarray(a) != 0) for a in jax.tree_util.tree_leaves(continuation.carry["dft_planes"]))
    for pair in continuation.carry["dft_planes"]:
        assert len(pair) == 2


@pytest.mark.slow
@pytest.mark.parametrize("graded", [False, True])
def test_cpml_debye_lorentz_auxiliaries(graded):
    sim = model(graded=graded, poles=True)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, entry="run", compute_s_params=False)
    continuation, _, _ = chain(prepared, (5, 1, 13, 18))
    assert {"cpml", "debye", "lorentz"} <= set(continuation.carry)


@pytest.mark.slow
def test_padding_survives_every_checkpoint(tmp_path):
    from rfx.stepping.vector_pad import force_pad
    sim = model()
    with force_pad("aligned"):
        prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False)
        assert prepared.pad is not None
        continuation = rs.initialize(prepared)
        assert tuple(continuation.carry["fdtd"].ex.shape) == tuple(prepared.pad.padded)
        for length in (5, 13, 19):
            continuation, chunk = rs.advance(prepared, None, continuation, length)
            rs.save_segment(tmp_path, prepared, continuation, chunk)
            loaded = rs.load_segment(tmp_path, prepared)
            observers.bits(continuation.carry, loaded.continuation.carry)
            continuation = loaded.continuation
        final = rs.finalize(prepared, continuation, loaded.chunks)
        assert tuple(final.final_fields.ex.shape) == tuple(prepared.pad.shape)


@pytest.mark.parametrize("kwargs", [{"distributed": True}, {"devices": [0, 1]}, {"until_decay": 1e-3}, {"until_decay": 0.0, "entry": "run"}, {"until_identified": True}])
def test_lane_refusals(kwargs, before_step):
    with pytest.raises(rs.UnsupportedLaneError):
        rs.prepare(model(), total_steps=TOTAL_STEPS, **kwargs)


@pytest.mark.parametrize("route", ["devices", "default-device", "cpu-listed-on-a-gpu-host"])
def test_non_cpu_backend_refused(route, monkeypatch, before_step):
    from rfx.resumable import preparation

    listed = {"devices": "gpu", "cpu-listed-on-a-gpu-host": "cpu"}.get(route)
    kwargs = {"devices": [SimpleNamespace(platform=listed)]} if listed else {}
    if route != "devices":
        binding = preparation.runtime_binding()
        monkeypatch.setattr(preparation, "runtime_binding", lambda: {**binding, "backend": "gpu"})
    with pytest.raises(rs.UnsupportedLaneError, match="gpu backend is unsupported"):
        rs.prepare(model(), total_steps=TOTAL_STEPS, **kwargs)


def test_unknown_leaf_and_owner_refusals():
    with pytest.raises(rs.UnsupportedContinuationLeafError, match="unsupported carry keys.*waveguide_port_accs"):
        split({"waveguide_port_accs": jnp.zeros(())})
    with pytest.raises(rs.UnsupportedContinuationLeafError):
        split({"unclassified": jnp.zeros(())})
    from rfx.measurement.plan import MeasurementPlan, Owner, TimeBase
    plan = MeasurementPlan("run", TimeBase(1e-12, TOTAL_STEPS), (Owner("alien", "unclassified", ()),))
    with pytest.raises(rs.UnsupportedOwnerError):
        validate_owners(plan)


def test_opaque_callable_only_refused_on_durable_save(tmp_path):
    prepared = rs.prepare(model(opaque=True), total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    assert continuation.step == 5
    with pytest.raises(rs.UnsupportedOpaqueSourceError):
        rs.save_segment(tmp_path, prepared, continuation, chunk)


def test_owner_source_and_concrete_weights_are_content_bound(tmp_path):
    from rfx.measurement.plan import Channel, MeasurementPlan, NodeArrays, Owner, TimeBase
    nodes = NodeArrays(component=np.asarray([2], dtype=np.int8), i=np.asarray([1]), j=np.asarray([2]), k=np.asarray([3]), weight=np.asarray([1.0], dtype=np.float32))
    source = {"normal": "x", "geometry": (1.0, 2.0)}
    owner = Owner("owner", "dft_plane", (Channel("ez", "E", nodes),), source=source)
    plan = MeasurementPlan("run", TimeBase(1e-12, TOTAL_STEPS), (owner,))
    changed_source = dataclasses.replace(plan, owners=(dataclasses.replace(owner, source={**source, "normal": "y"}),))
    changed_nodes = dataclasses.replace(nodes, weight=np.asarray([2.0], dtype=np.float32))
    changed_weights = dataclasses.replace(plan, owners=(dataclasses.replace(owner, channels=(dataclasses.replace(owner.channels[0], nodes=changed_nodes),)),))
    assert digest(plan) != digest(changed_source)
    assert digest(plan) != digest(changed_weights)
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    rs.save_segment(tmp_path, prepared, continuation, chunk)
    for changed in (changed_source, changed_weights):
        wrong = dataclasses.replace(prepared, binding=digest({"base": prepared.binding, "plan": changed}))
        with pytest.raises(rs.BindingMismatchError):
            rs.load_segment(tmp_path, wrong)


def test_parameter_mismatch_and_incomplete_schema(tmp_path):
    sim, parameters, _, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    continuation, chunk = rs.advance(prepared, parameters, rs.initialize(prepared, parameters), 5)
    rs.save_segment(tmp_path, prepared, continuation, chunk, parameters=parameters)
    wrong = {"eps_override": parameters["eps_override"] + jnp.float32(0.5)}
    with pytest.raises(rs.ParameterMismatchError):
        rs.load_segment(tmp_path, prepared, parameters=wrong)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["warmup_cut_applied"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(rs.IncompleteManifestError):
        rs.load_segment(tmp_path, prepared, parameters=parameters)


@pytest.mark.slow
@pytest.mark.parametrize("defect", ["checksum", "missing_file", "gap", "overlap", "schema", "missing_compensation"])
def test_real_disk_defects_are_detected(tmp_path, defect):
    prepared = rs.prepare(model(streaming=True), total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    rs.save_segment(tmp_path, prepared, continuation, chunk)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["entries"][0]
    path = tmp_path / entry["files"]["carry"]["name"]
    expected = rs.ChecksumMismatchError
    if defect == "checksum":
        chunk_path = tmp_path / entry["files"]["chunk"]["name"]
        with chunk_path.open("ab") as stream:
            stream.write(b"corrupted")
    elif defect == "missing_file":
        path.unlink()
        expected = rs.IncompleteManifestError
    elif defect in ("gap", "overlap"):
        entry["start"] = 1 if defect == "gap" else -1
        expected = rs.ChunkRangeError
    elif defect == "schema":
        manifest["schema"] = "wrong-schema"
        expected = rs.SchemaMismatchError
    else:
        import h5py
        compensation_index = next(i for i, (leaf_path, _) in enumerate(jax.tree_util.tree_flatten_with_path(prepared.initial_carry)[0])
                                  if "['dft_planes']" in jax.tree_util.keystr(leaf_path) and jax.tree_util.keystr(leaf_path).endswith("[1]"))
        with h5py.File(path, "r+") as handle:
            del handle["leaves"][str(compensation_index)]
        entry["files"]["carry"]["sha256"] = file_checksum(path)
        expected = rs.ContinuationStructureError
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(expected):
        rs.load_segment(tmp_path, prepared)


@pytest.mark.slow
def test_finalize_refuses_nonzero_start_incomplete_and_duplicate_ranges():
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunks, _ = chain(prepared, (11, 13, 13))
    for malformed in (chunks[1:], (chunks[0], chunks[0], *chunks[1:]), chunks[:-1]):
        with pytest.raises(rs.ChunkRangeError):
            rs.finalize(prepared, continuation, malformed)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("entry", ["forward", "run"])
def test_waveguide_ports_refused(entry, graded, before_step):
    sim = waveguide_model(graded=graded)
    with pytest.raises(rs.UnsupportedLaneError, match="waveguide ports"):
        rs.prepare(sim, entry=entry, total_steps=TOTAL_STEPS, **ordinary_kwargs(entry))


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("form", ["parameter", "fixed", "implicit", "mapping"])
def test_design_sigma_override_refused(graded, form, before_step):
    sim, eps, _, request = parameterized_model(graded, streaming=True)
    sigma = {"design_sigma_override": jnp.full_like(eps["design_eps_override"], 0.005)}
    if form == "parameter":
        options = {"parameters": sigma, **eps}
    elif form == "mapping":
        options = {"parameters": {**eps, **sigma}}
    elif form == "fixed":
        options = {"parameters": eps, **sigma}
    else:
        options = {**eps, **sigma}
    with pytest.raises(rs.UnsupportedDynamicLeafError, match="design_sigma_override"):
        rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False, **request, **options)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("name", ["eps_override", "design_eps_override"])
def test_fixed_override_refused(graded, name, before_step):
    design = name == "design_eps_override"
    sim, fixed, _, request = parameterized_model(graded, streaming=design)
    parameters = {"pec_mask_override": jnp.zeros(sim._build_realized_grid().shape, dtype=bool)} if design else {}
    with pytest.raises(rs.UnsupportedDynamicLeafError, match=rf"{name}.*parameters"):
        rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **fixed, **request)


def test_design_sigma_default_is_inactive():
    parameters = {"design_sigma_override": None}
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, design_sigma_override=None, parameters=parameters)
    assert rs.initialize(prepared, parameters).parameters == {}


@pytest.mark.parametrize("medium", ["debye", "lorentz", "mixed"])
def test_uniform_dispersive_parameters_refused(medium, before_scan):
    sim, parameters, _, request = parameterized_model(poles=True)
    if medium != "mixed":
        other = "lorentz" if medium == "debye" else "debye"
        sim._geometry = [g for g in sim._geometry if g.material_name != other]
    options = {"parameters": parameters} if medium == "mixed" else parameters
    with pytest.raises(rs.UnsupportedLaneError, match="uniform.*Debye or Lorentz.*parameters"):
        rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False, **request, **options)


@pytest.mark.slow
@pytest.mark.parametrize("graded", [False, True])
def test_equal_request_run_forward_final_field_bit_identity(graded):
    sim = model(graded=graded, streaming=True)
    run_plan = rs.prepare(sim, total_steps=TOTAL_STEPS, entry="run", compute_s_params=False)
    forward_plan = rs.prepare(sim, total_steps=TOTAL_STEPS, entry="forward", checkpoint=False)
    _, _, run_result = chain(run_plan, (5, 11, 21))
    _, _, forward_result = chain(forward_plan, (5, 11, 21))
    for name in ("ex", "ey", "ez", "hx", "hy", "hz", "step"):
        assert np.all(np.isfinite(getattr(run_result.final_fields, name)))
        assert np.all(np.isfinite(getattr(forward_result.final_fields, name)))
        np.testing.assert_array_equal(getattr(run_result.final_fields, name), getattr(forward_result.final_fields, name))


@pytest.mark.slow
def test_leaf_inventory_is_exhaustive_and_disjoint():
    from rfx.resumable.inventory import leaf_inventory, rehydrate
    prepared = rs.prepare(model(streaming=True, wire=True), total_steps=TOTAL_STEPS, checkpoint=False,
                          port_s11_freqs=jnp.asarray(FREQUENCIES))
    inventory = leaf_inventory(rehydrate(prepared.initial_carry, prepared.record_template), prepared.measurement)
    assert set(inventory.values()) <= {"persisted_carry", "chunked_record", "immutable_rebound", "refused"}
    assert len(inventory) == len(jax.tree_util.tree_leaves(prepared.initial_carry)) + len(jax.tree_util.tree_leaves(prepared.record_template)) + len(prepared.measurement.owners)


@pytest.mark.slow
def test_lumped_port_records_and_accumulators_are_retained():
    sim = model(driven=False, streaming=True)
    from rfx import GaussianPulse
    sim.add_port(position=(12e-3, 11e-3, 9e-3), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=8e9, bandwidth=0.8))
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False, port_s11_freqs=jnp.asarray(FREQUENCIES))
    continuation, chunks, _ = chain(prepared, (1, 17, 19))
    assert "lumped_sparam_accs" in continuation.carry
    assert "sparam_time_records" not in continuation.carry


@pytest.mark.slow
def test_advance_refuses_empty_negative_and_complete_ranges():
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, checkpoint=False)
    initial = rs.initialize(prepared)
    for size in (0, -1, True):
        with pytest.raises(rs.ChunkRangeError):
            rs.advance(prepared, None, initial, size)
    complete, _, _ = chain(prepared, (TOTAL_STEPS,))
    with pytest.raises(rs.ChunkRangeError):
        rs.advance(prepared, None, complete, 1)


@pytest.mark.parametrize("graded,interval", [(False, 1), (False, 2), (True, 1)])
def test_all_snapshots_are_refused(graded, interval):
    from rfx.simulation import SnapshotSpec
    with pytest.raises(rs.UnsupportedLaneError, match="snapshot"):
        rs.prepare(model(graded=graded), total_steps=TOTAL_STEPS,
                   snapshot=SnapshotSpec(components=("ez",), interval=interval))


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("with_frequencies", [False, True])
def test_lumped_port_jvp_is_refused(graded, with_frequencies):
    from rfx import GaussianPulse
    sim = model(graded=graded, driven=False, streaming=True)
    sim.add_port(position=(12e-3, 11e-3, 9e-3), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=8e9, bandwidth=0.8))
    with pytest.raises(rs.UnsupportedLaneError, match="lumped port differentiable parameters"):
        rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False,
                   **({"port_s11_freqs": jnp.asarray(FREQUENCIES)} if with_frequencies else {}),
                   eps_override=jnp.ones(sim._build_realized_grid().shape, dtype=jnp.float32))


@pytest.mark.slow
def test_precision_mismatch_payload_is_named_refusal(tmp_path):
    import h5py
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    rs.save_segment(tmp_path, prepared, continuation, chunk)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    info = manifest["entries"][0]["files"]["carry"]
    payload = tmp_path / info["name"]
    with h5py.File(payload, "r+") as handle:
        handle["leaves"]["0"].attrs["dtype"] = "float64"
        handle["leaves"]["0"].attrs["dtype_str"] = "<f8"
    info["sha256"] = file_checksum(payload)
    path.write_text(json.dumps(manifest))
    with pytest.raises(rs.ContinuationStructureError):
        rs.load_segment(tmp_path, prepared)


@pytest.mark.slow
@pytest.mark.parametrize("defect", ["source", "weights"])
def test_changed_measurement_descriptor_is_refused_before_load(tmp_path, defect):
    prepared = rs.prepare(model(streaming=True), total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    rs.save_segment(tmp_path, prepared, continuation, chunk)
    plan = prepared.measurement
    owners = list(plan.owners)
    if defect == "source":
        index = next(i for i, owner in enumerate(owners) if owner.kind == "ntff")
        owner = owners[index]
        source = owner.source._replace(freqs=owner.source.freqs * 1.001)
        owners[index] = dataclasses.replace(owner, source=source)
    else:
        index = next(i for i, owner in enumerate(owners) if owner.kind == "dft_plane")
        owner = owners[index]
        channel = owner.channels[0]
        nodes = dataclasses.replace(channel.nodes, weight=channel.nodes.weight * 2)
        owners[index] = dataclasses.replace(owner, channels=(dataclasses.replace(channel, nodes=nodes),))
    changed_plan = dataclasses.replace(plan, owners=tuple(owners))
    changed_descriptor = {**prepared.descriptor, "arguments": {**prepared.descriptor["arguments"], "measurement": changed_plan}}
    changed = dataclasses.replace(prepared, descriptor=changed_descriptor, measurement=changed_plan)
    with pytest.raises(rs.BindingMismatchError):
        rs.load_segment(tmp_path, changed)


def test_multi_drive_adi_and_subgrid_are_named_refusals():
    with pytest.raises(rs.UnsupportedLaneError):
        rs.prepare(model(wire=True), total_steps=TOTAL_STEPS, entry="run")
    for attr, value in (("_solver", "adi"), ("_refinement", object())):
        sim = model()
        setattr(sim, attr, value)
        with pytest.raises(rs.UnsupportedLaneError):
            rs.prepare(sim, total_steps=TOTAL_STEPS)


@pytest.mark.slow
@pytest.mark.parametrize("graded,streaming", [(False, False), (True, False), (False, True), (True, True)])
def test_reprepared_binding_ignores_parameter_values_but_payload_binds_them(tmp_path, graded, streaming):
    sim, p0, _, request = parameterized_model(graded, streaming=streaming)
    p1 = jax.tree_util.tree_map(lambda a: a + jnp.float32(0.25), p0)
    first = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=p0, **request, checkpoint=False)
    continuation, chunk = rs.advance(first, p1, rs.initialize(first, p1), 5)
    rs.save_segment(tmp_path, first, continuation, chunk, parameters=p1)
    second = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=p1, **request, checkpoint=False)
    assert first.binding == second.binding
    loaded = rs.load_segment(tmp_path, second, parameters=p1)
    observers.bits(continuation.carry, loaded.continuation.carry)
    with pytest.raises(rs.ParameterMismatchError):
        rs.load_segment(tmp_path, second, parameters=p0)


@pytest.mark.slow
def test_coaxial_refusal_and_opaque_wire_waveform_refused_on_save(tmp_path):
    from rfx import Simulation
    sim = Simulation(freq_max=16e9, domain=(24e-3, 22e-3, 100e-3), dx=1e-3,
                     boundary="cpml", cpml_layers=4)
    sim.add_coaxial_port((12e-3, 11e-3, 20e-3), face="top", pin_length=5e-3,
                         pin_radius=1e-3, outer_radius=4e-3,
                         waveform=lambda t: jnp.exp(-((t - 8e-12) / 2e-12) ** 2))
    sim.add_probe((12e-3, 11e-3, 12e-3), "ez")
    with pytest.raises(rs.UnsupportedLaneError):
        rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False)
    from rfx import Box
    sim = model(driven=False)
    sim.add(Box((9e-3, 9e-3, 8e-3), (11e-3, 13e-3, 9e-3)), material="pec")
    sim.add_port(position=(10e-3, 11e-3, 9e-3), component="ez", extent=2e-3,
                 impedance=50.0, direction="-x", waveform=lambda t: jnp.sin(t))
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False)
    assert prepared.opaque_sources
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    with pytest.raises(rs.UnsupportedOpaqueSourceError):
        rs.save_segment(tmp_path, prepared, continuation, chunk)


@pytest.mark.slow
def test_parameterized_binding_still_binds_model_and_grid():
    sim, parameters, _, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    sim.add_material("dielectric", eps_r=3.0, sigma=0.005)
    changed = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    assert changed.binding != prepared.binding
    from rfx import Simulation
    grids = [Simulation(freq_max=16e9, domain=tuple(scale * d for d in (24e-3, 22e-3, 20e-3)),
                        dx=scale * 1e-3, boundary="pec") for scale in (1.0, 1.2)]
    original_grid, scaled_grid = (sim._build_realized_grid() for sim in grids)
    assert original_grid.shape == scaled_grid.shape == parameters["eps_override"].shape
    assert original_grid.dx != scaled_grid.dx and original_grid.dt != scaled_grid.dt
    grid_bindings = [rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters,
                                **request, checkpoint=False).binding for sim in grids]
    assert grid_bindings[0] != grid_bindings[1]


@pytest.mark.slow
@pytest.mark.parametrize("family", ["coaxial", "msl", "waveguide"])
def test_port_declarations_canonicalize_and_record_opaque_waveforms(family):
    from rfx import CoaxialPort
    from rfx.api._spec import _MSLPortEntry
    def waveform(t):
        return jnp.sin(t)
    if family == "coaxial":
        port = CoaxialPort((12e-3, 11e-3, 20e-3), "top", 5e-3, 1e-3, 4e-3, 50.0, waveform)
    elif family == "msl":
        port = _MSLPortEntry("port", (10e-3, 11e-3, 0.0), 2e-3, 1e-3, "+x", 50.0, waveform)
    else:
        sim = waveguide_model()
        port = dataclasses.replace(sim._waveguide_ports[0], waveform=waveform)
        sim._waveguide_ports[0] = port
        with pytest.raises(rs.UnsupportedLaneError, match="waveguide ports"):
            rs.prepare(sim, total_steps=TOTAL_STEPS)
    opaque = []
    binding = digest(port, opaque=opaque)
    assert binding == digest(port)
    assert len(opaque) == 1 and opaque[0].endswith(waveform.__qualname__)


@pytest.mark.parametrize("parameters", [
    {"dynamic": {"ctx/dt": jnp.float32(1e-12)}},
    {"dynamic": {"ctx/dft_meta/0/3": jnp.asarray([5e9, 7e9], dtype=jnp.float32)}},
    {"dynamic": {"probe_table/0/weights": jnp.ones(1, dtype=jnp.float32)}},
    *[{key: jnp.asarray([5e9, 7e9], dtype=jnp.float32)}
      for key in ("port_s11_freqs", "s_param_freqs", "rlc_values_override", "tfsf_angle_override", "unknown")],
])
def test_compiled_operand_parameters_are_refused(parameters):
    with pytest.raises(rs.UnsupportedDynamicLeafError, match="dynamic ctx/dt.*DFT frequencies.*probe weights"):
        rs.prepare(model(streaming=True), total_steps=TOTAL_STEPS, parameters=parameters)


@pytest.mark.parametrize("family", ["tfsf", "rlc_states", "wire_refplane_accs", "coax", "msl", "waveguide_jvp", "graded_snapshot"])
def test_untested_families_fail_closed(family):
    from rfx.simulation import SnapshotSpec
    sim = model()
    options = {}
    attrs = {"tfsf": "_tfsf", "rlc_states": "_lumped_rlc", "coax": "_coaxial_ports", "msl": "_msl_ports"}
    if family == "rlc_states":
        sim.add_lumped_rlc((12e-3, 11e-3, 9e-3), R=50.0, L=1e-9, C=1e-12)
    elif family == "msl":
        sim.add_msl_port((10e-3, 11e-3, 9e-3), width=2e-3, height=1e-3)
    elif family in attrs:
        setattr(sim, attrs[family], (object(),))
    elif family == "wire_refplane_accs":
        sim = model(wire=True)
        sim._ports[0] = dataclasses.replace(sim._ports[0], reference_plane_cells=2)
    elif family == "waveguide_jvp":
        sim = waveguide_model()
        options["parameters"] = {"eps_override": jnp.ones(sim._build_realized_grid().shape)}
    else:
        sim = model(graded=True)
        options.update(entry="run", compute_s_params=False,
                       snapshot=SnapshotSpec(components=("ez",), interval=1))
    messages = {"tfsf": "_tfsf", "rlc_states": "_lumped_rlc",
                "wire_refplane_accs": "wire reference planes", "coax": "_coaxial_ports",
                "msl": "_msl_ports", "waveguide_jvp": "waveguide ports",
                "graded_snapshot": "snapshots"}
    with pytest.raises(rs.UnsupportedLaneError, match=messages[family]):
        rs.prepare(sim, total_steps=TOTAL_STEPS, **options)


@pytest.mark.parametrize("options", [
    {"ringdown": 1}, {"report_every": 1}, {"checkpoint_segments": 2},
    {"checkpoint_every": 2}, {"gradient": "adjoint"}, {"n_warmup": 1},
])
def test_additional_lane_refusals(options):
    with pytest.raises(rs.UnsupportedLaneError):
        rs.prepare(model(), total_steps=TOTAL_STEPS, **options)


@pytest.mark.slow
def test_block_snapshot_refusal():
    from rfx.simulation import SnapshotSpec
    with pytest.raises(rs.UnsupportedLaneError):
        rs.prepare(model(), total_steps=TOTAL_STEPS, snapshot=SnapshotSpec(components=("ez",), interval=2))


def test_total_steps_mismatch_on_load(tmp_path):
    sim = model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    rs.save_segment(tmp_path, prepared, continuation, chunk)
    changed = rs.prepare(sim, total_steps=TOTAL_STEPS + 1, checkpoint=False)
    with pytest.raises(rs.BindingMismatchError):
        rs.load_segment(tmp_path, changed)


def test_runtime_binding_refusal(tmp_path, monkeypatch):
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, checkpoint=False)
    state, chunk = rs.advance(prepared, None, rs.initialize(prepared), 5)
    rs.save_segment(tmp_path, prepared, state, chunk)
    runtime = rs.read_manifest(tmp_path)["runtime"]
    assert {"rfx_version", "jax_version", "jaxlib_version", "numpy_version",
            "XLA_FLAGS", "jax_default_matmul_precision", "backend", "platform_version",
            "device_kind", "cpu_model"} <= runtime.keys()
    assert len(runtime["rfx_python_tree"]) == 64
    if runtime["backend"] == "cpu":
        assert runtime["cpu_model"]
    monkeypatch.setenv("XLA_FLAGS", os.environ.get("XLA_FLAGS", "") + " ")
    with pytest.raises(rs.BindingMismatchError):
        rs.load_segment(tmp_path, prepared)


class _Dispatch:
    def forward(self, *, stepper=uniform_loop.run, drives=1):
        self.cached = True
        return tuple(stepping.advance(SimpleNamespace(grid="grid", materials="material"),
                                      stepper, None, None, 7) for _ in range(drives))


def test_stage_is_scoped_and_retains_materials():
    sim = _Dispatch()
    assert capture_request(sim, "forward", {}) == ("uniform", ("grid", ["material"], 7), {})
    assert not hasattr(sim, "cached")
    assert package_request(sim, "forward", {}, "uniform", 42) == (42,)
    assert not hasattr(sim, "cached")
    with pytest.raises(rs.UnsupportedLaneError, match="did not reach"):
        capture_request(sim, "forward", {"drives": 0})
    assert sim.forward(stepper=lambda grid, materials, n: materials.pop()) == ("material",)


def test_stage_refuses_graded_reporting_before_scan(before_scan):
    options = dict(n_steps=7, compute_s_params=False, skip_preflight=True, report_every=2)
    with pytest.raises(rs.UnsupportedLaneError, match="unsupported stepper run_nonuniform_until_decay"):
        capture_request(model(graded=True), "run", options)


@pytest.mark.parametrize("lane,drives,reason", [
    ("graded", 1, "changed its prepared lane"),
    ("uniform", 2, "multi-drive"),
    ("uniform", 0, "did not consume"),
], ids=["lane", "multi-drive", "unused"])
def test_supply_refuses_wrong_dispatch(lane, drives, reason):
    with pytest.raises(rs.UnsupportedLaneError, match=reason):
        package_request(_Dispatch(), "forward", {"drives": drives}, lane, 42)


def test_untested_carry_and_declaration_refused(before_step):
    from rfx import Simulation

    sim = Simulation(freq_max=16e9, domain=(24e-3, 22e-3, 20e-3), dx=1e-3,
                     boundary="cpml", cpml_layers=4)
    sim.add_current_moment_monitor((4e-3, 4e-3, 5e-3), (16e-3, 12e-3, 7e-3), 2e-3, FREQUENCIES)
    with pytest.raises(rs.UnsupportedLaneError, match="current_moments"):
        rs.prepare(sim, total_steps=TOTAL_STEPS)
    with pytest.raises(rs.UnsupportedContinuationLeafError, match="current_moments"):
        split({"current_moments": jnp.zeros(())})


@pytest.mark.parametrize("graded,control", [(False, "report_every"), (True, "checkpoint_every")])
def test_captured_loop_control_refused(monkeypatch, before_scan, graded, control):
    from rfx.resumable import preparation

    def capture_with_control(*args, **kwargs):
        lane, operands, options = capture_request(*args, **kwargs)
        return lane, operands, {**options, control: 2}

    monkeypatch.setattr(preparation, "capture_request", capture_with_control)
    with pytest.raises(rs.UnsupportedLaneError, match=control):
        rs.prepare(model(graded=graded), total_steps=TOTAL_STEPS, checkpoint=False)


@pytest.mark.parametrize("parameters", [{}, {"eps_override": 1.0}])
def test_run_refuses_parameters(parameters, before_step):
    with pytest.raises(rs.UnsupportedDynamicLeafError, match="run.*parameters"):
        rs.prepare(model(), total_steps=TOTAL_STEPS, entry="run", parameters=parameters)


@pytest.mark.parametrize("registry", ["DECLARATIONS", "DEVICE_DECLARATIONS"])
def test_new_declaration_refused(registry, monkeypatch, before_step):
    sim = model()
    sim._future_ports = [object()]
    if registry == "DECLARATIONS":
        value = (*_declarations.DECLARATIONS, ("_future_ports", "entries"))
    else:
        value = _declarations.DEVICE_DECLARATIONS | {"_future_ports"}
    monkeypatch.setattr(_declarations, registry, value)
    with pytest.raises(rs.UnsupportedLaneError, match="_future_ports"):
        rs.prepare(sim, total_steps=TOTAL_STEPS)


def _changed(attr, value):
    sim = model(streaming=attr in ("_cpml_layers", "_cpml_kappa_max"))
    setattr(sim, attr, value)
    return sim


def _changed_source(**changes):
    sim = model()
    sim._ports[0] = dataclasses.replace(sim._ports[0], **changes)
    return sim


@pytest.mark.parametrize("build,reason", [
    pytest.param(lambda: model(streaming=True).add_floquet_port(10e-3), "add_floquet_port", id="floquet"),
    pytest.param(lambda: model().add_pinned_sheet(plane_index=6, i_range=(2, 5), j_range=(2, 5)),
                 "add_pinned_sheet", id="pinned"),
    pytest.param(lambda: model().add_wall_loss(sigma_bulk=5.8e7, f0=1e9, faces="x_lo"),
                 "add_wall_loss", id="wall-loss"),
    pytest.param(lambda: sheet_model(sigma_bulk=999999), "add_thin_conductor.*sigma_bulk", id="dc-film"),
    pytest.param(lambda: sheet_model(surface_impedance_f0=5e9), "add_thin_conductor.*surface_impedance_f0",
                 id="impedance-sheet"),
    pytest.param(lambda: model().add_thin_conductor(model()._geometry[0].shape), "planar Box", id="thick"),
    pytest.param(lambda: model().add(Sphere((.01, .01, .01), .002), material="dielectric"), "Box", id="sphere"),
    pytest.param(lambda: model().add(model()._geometry[0].shape, material="extra"),
                 "extra.*chi2", id="library"),
    pytest.param(lambda: model().add_material("new", chi3=1e-19), "chi3", id="kerr"),
    pytest.param(lambda: model().add_material("new", eps_r=(1., 2., 3.)), "eps_r", id="anisotropic"),
    pytest.param(lambda: model().add_material("new", eps_r=np.eye(3)), "eps_r", id="tensor"),
    pytest.param(lambda: model().add_material("new", sigma=np.ones(3)), "sigma", id="sigma"),
    pytest.param(lambda: model().add_material("new", mu_r=np.eye(3)), "mu_r", id="mu"),
    pytest.param(lambda: model().add_material("new", debye_poles=[DebyePole(np.ones(3), 1e-11)]),
                 "debye_poles", id="debye-array"),
    pytest.param(lambda: model().add_material("new", lorentz_poles=[LorentzPoleMap(1., 1., 1.)]),
                 "lorentz_poles", id="pole-map"),
    pytest.param(lambda: model().add_material("new", lorentz_poles=[lorentz_pole(1., 1., 1., relative=True)]),
                 "lorentz_poles", id="relative"),
    pytest.param(lambda: model().add_polarized_source((.01, .01, .01), polarization="slant45",
                                                      amplitude_kind="field"), "add_polarized_source", id="polarized"),
    pytest.param(lambda: _changed_source(component="hx"), "add_source.*hx", id="magnetic"),
    pytest.param(lambda: _changed_source(amplitude_kind="other"), "amplitude_kind", id="amplitude"),
    pytest.param(lambda: _changed_source(allow_in_absorber=True), "allow_in_absorber", id="absorber"),
    pytest.param(lambda: _changed_source(direction="+x"), "direction", id="direction"),
    pytest.param(lambda: _changed_source(radius=1e-4), "radius", id="radius"),
    pytest.param(lambda: _changed_source(terminates=(0,)), "terminates", id="terminates"),
    pytest.param(lambda: _changed_source(excite=False), "excite", id="passive"),
    pytest.param(lambda: model().add_vector_probe((.01, .01, .01)), "add_vector_probe", id="vector"),
    pytest.param(lambda: model().add_probe((.01, .01, .01), "ez", allow_in_absorber=True),
                 "allow_in_absorber", id="probe-pad"),
    pytest.param(lambda: model().add_dft_plane_probe(axis="y", coordinate=.01), "add_dft_plane_probe", id="dft"),
    pytest.param(lambda: model().add_dft_plane_probe(axis="x", coordinate=.01, region=(2, 4, 2, 4)),
                 "add_dft_plane_probe.*region", id="crop"),
    pytest.param(lambda: model().add_flux_monitor(axis="y", coordinate=.01), "add_flux_monitor", id="flux"),
    pytest.param(lambda: model().add_flux_monitor(axis="x", coordinate=.01, dft_window="hann"),
                 "dft_window", id="window"),
    pytest.param(lambda: _changed("_boundary_spec", BoundarySpec("pec", "pec", "pmc")), "boundary", id="pmc"),
    pytest.param(lambda: _changed("_boundary_spec", BoundarySpec("pec", "pec", Boundary("pec", "pec", conformal=True))),
                 "conformal", id="conformal"),
    pytest.param(lambda: _changed("_boundary_spec", BoundarySpec("cpml", "cpml", Boundary("cpml", "cpml", lo_thickness=3))),
                 "lo_thickness", id="face-thickness"),
    *[pytest.param(lambda key=key, value=value: _changed(key, value), reason, id=key[1:])
      for key, value, reason in (
          ("_mode", "2d_tmz", "mode"), ("_solver", "adi", "solver"),
          ("_precision", "mixed", "precision"), ("_stencil_order", 4, "stencil_order"),
          ("_interface_eps", "dual_average", "interface_eps"), ("_snap", "nearest", "snap"),
          ("_pec_occupancy_model", "kottke", "pec_occupancy_model"),
          ("_cpml_layers", 7, "cpml_layers"), ("_cpml_kappa_max", 2., "cpml_kappa_max"),
          ("_boundary_spec", BoundarySpec(x="pec", y="cpml", z="pec"), "boundary"),
          ("_boundary_scalar_spec", ("pec", BoundarySpec.uniform("pec")), "boundary"),
          ("_periodic_axes", "x", "periodic_axes"), ("_pec_faces", {"x_lo"}, "PEC faces"),
          ("_dx", None, "automatic mesh"),
          ("_dx_profile", np.full(24, .001), "dx_profile"), ("_dy_profile", np.full(22, .001), "dy_profile"),
          ("_dt_pin", 1e-12, "dt"), ("_dt_min_cell", .001, "dt_min_cell"),
          ("_nominal_profiles", {"z": np.full(20, .001)}, "nominal_profiles"),
          ("_refinement", {"factor": 2}, "add_refinement"), ("_internal_probe_indices", {1}, "add_probe"),
          ("_msl_auto_offset_min", {"port": 1}, "add_msl_port"),
          ("_msl_auto_probe_spacing", {"port": .001}, "add_msl_port"),
          ("_msl_auto_probe_lengths", {"port": (.001, .002)}, "add_msl_port"),
      )],
])
def test_uncovered_declaration_refused(build, reason, monkeypatch, before_step):
    monkeypatch.setitem(MATERIAL_LIBRARY, "extra", {"eps_r": 1., "chi2": 1.})
    sim = build()
    with pytest.raises(rs.UnsupportedLaneError, match=reason):
        rs.prepare(sim, total_steps=TOTAL_STEPS)


@pytest.mark.parametrize("entry,name,value", [
    pytest.param(entry, name, value, id=f"{entry}-{name}")
    for entry, requests in (
        ("forward", dict(tfsf_angle_override=0., design_box_holds_ports=True, pinned_sheet_layout=(),
                         emit_time_series=False, rlc_values_override={}, n_steps=2, exchange_interval=2,
                         subpixel_smoothing="full_tensor", unknown=True)),
        ("run", dict(until_identified=True, decay_check_interval=5, decay_min_steps=1, decay_max_steps=20,
                     decay_energy_consecutive=1, radiated_flux_box=(), flux_env_checks=2,
                     decay_monitor_component="hy", decay_monitor_position=(0., 0., 0.),
                     s_param_freqs=FREQUENCIES, s_param_n_steps=10, subpixel_smoothing=True,
                     conformal_pec=True, conformal_min_weight=.2, report_every=2, unknown=True)),
    )
    for name, value in requests.items()
])
def test_uncovered_keyword_refused(entry, name, value, before_step):
    with pytest.raises(rs.UnsupportedLaneError, match=name):
        rs.prepare(model(), total_steps=TOTAL_STEPS, entry=entry, **{name: value})


@pytest.mark.parametrize("name", ["mu_r_override", "design_occupancy_override"])
def test_uniform_only_override_refused_on_graded_grid(name, before_step):
    with pytest.raises(rs.UnsupportedDynamicLeafError, match=name):
        rs.prepare(model(graded=True), total_steps=TOTAL_STEPS, **{name: jnp.ones(1)})


@pytest.mark.parametrize("control", [
    "waveguide_ports", "mag_sources", "aniso_eps", "aniso_inv_eps", "kerr_chi3", "sheet_impedance",
])
def test_uncovered_staged_input_refused(monkeypatch, before_scan, control):
    from rfx.resumable import preparation
    stage = preparation._stage

    def inject(*args):
        lane, arguments, loop = stage(*args)
        return lane, {**arguments, control: [object()]}, loop

    monkeypatch.setattr(preparation, "_stage", inject)
    with pytest.raises(rs.UnsupportedLaneError, match=control):
        rs.prepare(model(), total_steps=TOTAL_STEPS)


@pytest.mark.parametrize("kind", ["field", "current", "port"])
def test_graded_resume_keeps_prepared_samples(kind):
    from rfx import Simulation

    sim = Simulation(freq_max=15e9, domain=(.005,) * 3, dx=.001, boundary="pec",
                     cpml_layers=0, dz_profile=np.array([.0009, .0011] + [.001] * 3))
    gain = [1.]

    def source(t):
        return gain[0] * jnp.ones_like(t)

    if kind == "port":
        sim.add_port((.002,) * 3, "ez", extent=.002, impedance=50., waveform=source)
    else:
        sim.add_source((.002,) * 3, "ez", amplitude_kind=kind, waveform=source)
    sim.add_probe((.002,) * 3, "ez")
    options = dict(checkpoint=False, skip_preflight=True)
    expected = np.asarray(sim.forward(n_steps=4, **options).time_series)
    prepared = rs.prepare(sim, total_steps=4, **options)
    state, _ = rs.advance(prepared, None, rs.initialize(prepared), 2)
    for gain[0] in (1., 2.):
        _, chunk = rs.advance(prepared, None, state, 2)
        np.testing.assert_array_equal(chunk.outputs, expected[2:])


def test_graded_preparation_keeps_the_unresolved_pulse_advisory():
    from rfx import GaussianPulse

    sim = model(graded=True, driven=False)
    sim.add_source((.012, .011, .009), "ez", waveform=GaussianPulse(f0=1e11, bandwidth=1.))
    with pytest.warns(UserWarning, match="pulse unresolved"):
        rs.prepare(sim, total_steps=4, checkpoint=False)
