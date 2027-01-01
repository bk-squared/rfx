"""Byte identity of interval solves and uninterrupted ordinary requests."""

import os
import subprocess
import sys
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx.resumable as rs
from rfx import Box, CWSource, GaussianPulse, ModulatedGaussian
from rfx.materials.lorentz import drude_pole
from rfx.resumable.digest import digest
from rfx.resumable.objects import array_template
from rfx.resumable.preparation import OVERRIDES
from rfx.stepping.vector_pad import force_pad

from . import observers
from .fixtures import (
    FREQUENCIES, MM, TOTAL_STEPS, chain, model, ordinary_kwargs, parameterized_model, sheet_model,
)
from .test_delayed_gaussian import cavity
from .test_resumable_jvp_restart import _initial_jvp, _jvp_chain

LANES = (False, True)
TAIL = (18, 18, 18)


def _package(result):
    """Keep every public array and expose the series for scan-output checks."""
    return array_template(result)[0], result.time_series


def _ordinary(sim, prepared, options, parameters):
    """Expose raw state before unpadding and check the observer against public dispatch."""
    kwargs = {**options, **parameters}
    raw, observed, pad = observers.observe(
        sim, entry=prepared.entry, total_steps=prepared.total_steps, **kwargs
    )
    direct = getattr(sim, prepared.entry)(n_steps=prepared.total_steps, **kwargs)
    return (
        observers.partition_observation(raw),
        observers.normalize_uniform(raw, pad)["fdtd"],
        _package(observed),
        _package(direct),
    )


def _joined(chunks, name):
    """Join interval leaves independently of the engine's concatenation."""
    return jax.tree_util.tree_map(
        lambda *xs: np.concatenate(xs), *(getattr(chunk, name) for chunk in chunks)
    )


def _check(prepared, reference, state, chunks, finished):
    """Check one primal or one tangent, including all time buffers and scan outputs."""
    (carry, records), fields, observed, direct = reference
    assert chunks[-1].end - chunks[-1].start == 1
    observers.bits((carry, records), (state.carry, _joined(chunks, "records")))
    outputs = direct[1] if prepared.lane == "graded" else (direct[1],)
    observers.bits(outputs, _joined(chunks, "outputs"))
    observers.bits(direct, observed)
    observers.bits(fields, finished[0])
    observers.bits(direct, finished[1])


def _check_primal(sim, prepared, options, state, chunks, final):
    reference = _ordinary(sim, prepared, options, state.parameters)
    _check(prepared, reference, state, chunks, (final.final_fields, _package(final.result)))


def _restart(directory, sim, *, lengths=TAIL, total=TOTAL_STEPS, entry="forward",
             parameters=None, **options):
    """Reload at each boundary, including the boundary before the singleton tail."""
    if entry == "forward":
        options.setdefault("checkpoint", False)
    prepared = rs.prepare(sim, entry=entry, total_steps=total, parameters=parameters, **options)
    assert prepared.descriptor["singleton_step"] == "counted-v1"
    state = rs.initialize(prepared, parameters)
    for length in lengths:
        state, chunk = rs.advance(prepared, parameters, state, length)
        rs.save_segment(directory, prepared, state, chunk, parameters=parameters)
        loaded = rs.load_segment(directory, prepared, parameters=parameters)
        state = loaded.continuation
    if lengths == TAIL:
        assert [chunk.end for chunk in loaded.chunks] == [18, 36, 37]
    final = rs.finalize(prepared, state, directory)
    _check_primal(sim, prepared, options, state, loaded.chunks, final)
    return prepared, loaded, final


def _nonzero(tree):
    return any(
        np.any(np.asarray(x) != 0)
        for x in jax.tree_util.tree_leaves(tree)
        if np.asarray(x).dtype != jax.dtypes.float0
    )


def _check_jvp(sim, prepared, options, parameters, direction, state, tangent, chunks, dots):
    """Differentiate the same ordinary request and compare the two JVP outputs separately."""
    def finish(c, cs):
        final = rs.finalize(prepared, c, cs)
        return final.final_fields, _package(final.result)

    primal, derivative = jax.jvp(
        lambda p: _ordinary(sim, prepared, options, p), (parameters,), (direction,)
    )
    finished, finished_dot = jax.jvp(finish, (state, chunks), (tangent, dots))
    _check(prepared, primal, state, chunks, finished)
    _check(prepared, derivative, tangent, dots, finished_dot)
    if "pec_mask_override" in direction:
        assert tangent.parameters["pec_mask_override"].dtype == jax.dtypes.float0
        assert not _nonzero(tangent.carry)
    else:
        assert _nonzero(derivative[0])
    return finished_dot[1][1]


def _loaded_jvp(directory, sim, prepared, options, parameters, direction):
    loaded = rs.load_segment(directory, prepared, parameters=parameters, parameter_tangent=direction)
    return _check_jvp(
        sim, prepared, options, parameters, direction, loaded.continuation,
        loaded.continuation_tangent, loaded.chunks, loaded.chunk_tangents,
    )


def _restart_jvp(directory, scene, *, lengths=TAIL, **extra):
    sim, parameters, direction, request = scene
    options = {"checkpoint": False, **request, **extra}
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **options)
    result = _jvp_chain(prepared, parameters, direction, lengths, directory=directory)
    if directory is None:
        _check_jvp(sim, prepared, options, parameters, direction, *result)
    else:
        _loaded_jvp(directory, sim, prepared, options, parameters, direction)
    return prepared, result


@pytest.mark.parametrize("graded", LANES, ids=["uniform-pec-primal", "graded-pec-primal"])
def test_forward_restart_with_one_step_tail(tmp_path, graded):
    _, _, final = _restart(tmp_path, model(graded=graded))
    assert np.any(np.asarray(final.result.time_series))


def _monitor_scene(graded, family):
    """Keep CPML and just the requested measurement family."""
    sim = model(graded=graded, streaming=True)
    if family not in ("dft", "dft-time"):
        sim._dft_planes.clear()
    if family != "dft-time":
        sim._time_recorded_dft_planes = set()
    if family != "flux":
        sim._flux_monitors.clear()
    if family != "ntff":
        sim._ntff = None
    return sim


@pytest.mark.slow
@pytest.mark.parametrize("graded,family", [
    pytest.param(graded, family, id=f"{'graded' if graded else 'uniform'}-{family}-primal")
    for family in ("cpml", "dft", "dft-time", "flux", "ntff", "debye", "lorentz")
    for graded in LANES
])
def test_family(tmp_path, graded, family):
    if family in ("debye", "lorentz"):
        sim = model(graded=graded, poles=True)
        other = "lorentz" if family == "debye" else "debye"
        sim._geometry = [g for g in sim._geometry if g.material_name != other]
    else:
        sim = _monitor_scene(graded, family)
    _, loaded, _ = _restart(tmp_path, sim)
    key = {"dft": "dft_planes", "dft-time": "dft_planes", "flux": "flux_monitors"}.get(family, family)
    assert jax.tree_util.tree_leaves(loaded.continuation.carry[key])
    if family == "dft-time":
        assert all("dft_time_records" in c.records for c in loaded.chunks)


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-pec-sheet-primal", "graded-pec-sheet-primal"])
def test_thin_conductor(tmp_path, graded):
    prepared, loaded, final = _restart(tmp_path, sheet_model(graded=graded), lengths=(18, 18, 1))
    assert prepared.lane == ("graded" if graded else "uniform")
    assert [chunk.end for chunk in loaded.chunks] == [18, 36, 37]
    assert np.any(np.asarray(final.result.time_series))


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-cpml16-primal", "graded-cpml16-primal"])
def test_default_cpml_layers(tmp_path, graded):
    sim = model(graded=graded, streaming=True, cpml_layers=16)
    assert sim._cpml_layers == 16
    _, loaded, _ = _restart(tmp_path, sim)
    assert jax.tree_util.tree_leaves(loaded.continuation.carry["cpml"])


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-pec-sheet-jvp-primal-tangent",
                                               "graded-pec-sheet-jvp-primal-tangent"])
def test_thin_conductor_jvp(tmp_path, graded):
    sim, parameters, direction, request = parameterized_model(graded, sheet=True)
    assert sim._thin_conductors
    prepared, _ = _restart_jvp(tmp_path, (sim, parameters, direction, request), lengths=(18, 18, 1))
    assert prepared.lane == ("graded" if graded else "uniform")


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-cpml16-jvp-primal-tangent", "graded-cpml16-jvp-primal-tangent"])
def test_default_cpml_layers_jvp(tmp_path, graded):
    sim, parameters, direction, request = parameterized_model(graded, streaming=True, cpml_layers=16)
    assert sim._cpml_layers == 16
    _restart_jvp(tmp_path, (sim, parameters, direction, request), lengths=(1, 17, 18, 1))


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-current-source-jvp-primal-tangent",
                                               "graded-current-source-jvp-primal-tangent"])
def test_current_source_jvp(tmp_path, graded):
    sim, parameters, direction, request = parameterized_model(graded, amplitude_kind="current")
    assert sim._ports[0].amplitude_kind == "current"
    _restart_jvp(tmp_path, (sim, parameters, direction, request), lengths=(18, 18, 1))


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform", "graded"])
@pytest.mark.parametrize("kind", ["checkpoint-default-primal", "checkpoint-default-jvp-primal-tangent"])
def test_forward_checkpoint_default(tmp_path, graded, kind):
    if kind.endswith("tangent"):
        _restart_jvp(tmp_path, parameterized_model(graded), lengths=(18, 18, 1), checkpoint=None)
    else:
        _restart(tmp_path, model(graded=graded), checkpoint=None)


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform", "graded"])
@pytest.mark.parametrize("kind", ["mu_r-material-primal", "mu_r-material-jvp-primal-tangent"])
def test_magnetic_material(tmp_path, graded, kind):
    if kind.endswith("tangent"):
        scene = parameterized_model(graded, mu_r=2.0)
        assert scene[0]._materials["dielectric"].mu_r == 2.0
        _restart_jvp(tmp_path, scene, lengths=(18, 18, 1))
    else:
        sim = model(graded=graded, mu_r=2.0)
        assert sim._materials["dielectric"].mu_r == 2.0
        _restart(tmp_path, sim)


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform", "graded"])
@pytest.mark.parametrize("drive", ["modulated-drude-primal", "cw-drude-primal"])
def test_drude_medium_and_drives(tmp_path, graded, drive):
    sim = model(graded=graded, driven=False)
    sim.add_material("drude", eps_r=1.0, lorentz_poles=[drude_pole(2 * np.pi * 6e9, 2 * np.pi * 1e9)])
    sim.add(Box((9 * MM, 9 * MM, 8 * MM), (11 * MM, 13 * MM, 10 * MM)), material="drude")
    if drive.startswith("modulated"):
        waveform = ModulatedGaussian(f0=8e9, bandwidth=0.8, cutoff=3.0)
    else:
        waveform = CWSource(f0=8e9, ramp_steps=2)
    sim.add_source((12 * MM, 11 * MM, 9 * MM), "ez", waveform=waveform, amplitude_kind="field")
    _, loaded, final = _restart(tmp_path, sim)
    assert jax.tree_util.tree_leaves(loaded.continuation.carry["lorentz"])
    assert np.any(np.asarray(final.result.time_series))


def _port(graded, kind, streaming=False):
    sim = model(graded=graded, driven=False, wire=kind == "wire", streaming=streaming)
    if kind == "lumped":
        sim.add_port(position=(12e-3, 11e-3, 9e-3), component="ez", impedance=50.0,
                     waveform=GaussianPulse(f0=8e9, bandwidth=0.8))
    return sim


@pytest.mark.parametrize("graded,kind,key", [
    (False, "lumped", "_lumped_sparam_comp"),
    (False, "wire", "_wire_sparam_comp"),
    (True, "lumped", "_graded_sparam_comp"),
    (True, "wire", "_graded_sparam_comp"),
], ids=["uniform-lumped-primal", "uniform-wire-primal", "graded-lumped-primal", "graded-wire-primal"])
def test_port_restart_preserves_compensation(tmp_path, graded, kind, key):
    _, loaded, final = _restart(tmp_path, _port(graded, kind), port_s11_freqs=jnp.asarray(FREQUENCIES))
    assert np.any(np.asarray(final.result.time_series))
    assert jax.tree_util.tree_leaves(loaded.continuation.carry[key])


def _override_scene(graded, name):
    """Vary a single step operand."""
    design = name.startswith("design_")
    sim, parameters, direction, options = parameterized_model(graded, streaming=design)
    if design:
        sim = _monitor_scene(graded, "cpml")
    if name in parameters:
        return sim, parameters, direction, options
    (base,) = parameters.values()
    (delta,) = direction.values()
    active = delta != 0
    if name == "design_occupancy_override":
        value = jnp.full_like(base, 0.1)
    elif name == "sigma_override":
        value = jnp.where(active, 0.005, 0.0).astype(base.dtype)
    elif name == "mu_r_override":
        value = jnp.ones_like(base)
    elif name == "pec_occupancy_override":
        value = jnp.where(active, 0.1, 0.0).astype(base.dtype)
    elif name == "pec_mask_override":
        value = active & (jnp.arange(base.shape[0])[:, None, None] == 9)
        assert np.any(np.asarray(value))
        delta = np.zeros(base.shape, dtype=jax.dtypes.float0)
    else:
        raise AssertionError(name)
    return sim, {name: value}, {name: delta}, options


@pytest.mark.slow
@pytest.mark.parametrize("graded,name", [
    pytest.param(graded, name, id=f"{'graded' if graded else 'uniform'}-{name}-jvp-primal-tangent")
    for name in sorted(OVERRIDES)
    for graded in LANES
    if not graded or name not in ("mu_r_override", "design_occupancy_override")
])
def test_override(tmp_path, graded, name):
    _restart_jvp(tmp_path, _override_scene(graded, name))


@pytest.mark.slow
@pytest.mark.parametrize("graded,family", [
    (False, "padding"), (True, "warmup"),
], ids=["uniform-forced-padding-primal", "graded-n_warmup-primal"])
def test_layout_and_clock(tmp_path, graded, family):
    options = {"n_warmup": 11} if graded else {}
    with force_pad("aligned") if family == "padding" else nullcontext():
        prepared, _, _ = _restart(tmp_path, model(graded=graded), lengths=(5, 13, 18, 1), **options)
        if graded:
            assert prepared.n_warmup == 11
        else:
            assert prepared.pad is not None


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform", "graded"])
@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("scene,lengths", [
    ("zero", (1, 5, 7, 9, 14, 1)), ("zero", (13, 13, 10, 1)), ("zero", (1,) * TOTAL_STEPS),
    ("streaming", (1, 5, 11, 7, 12, 1)), ("streaming", (1,) * TOTAL_STEPS),
], ids=["zero-mixed-primal", "zero-blocks-primal", "zero-singletons-primal",
        "streaming-wire-mixed-primal", "streaming-wire-singletons-primal"])
def test_boundary_chains(graded, entry, scene, lengths):
    live = scene == "streaming"
    sim = model(graded=graded, driven=live, streaming=live, wire=live)
    options = ordinary_kwargs(entry, wire=live)
    prepared = rs.prepare(sim, entry=entry, total_steps=TOTAL_STEPS, **options)
    state, chunks, final = chain(prepared, lengths)
    _check_primal(sim, prepared, options, state, chunks, final)


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-poles-primal", "graded-poles-primal"])
def test_mixed_poles(tmp_path, graded):
    _restart(tmp_path, model(graded=graded, poles=True), entry="run",
             lengths=(5, 1, 13, 17, 1), compute_s_params=False)


@pytest.mark.slow
def test_uniform_lumped_streaming_primal(tmp_path):
    _restart(tmp_path, _port(False, "lumped", streaming=True), lengths=(1, 17, 18, 1),
             port_s11_freqs=jnp.asarray(FREQUENCIES))


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-driven-primal", "graded-driven-primal"])
def test_driven_pec_cavity(tmp_path, graded):
    _restart(tmp_path, model(graded=graded), lengths=(5, 11, 20, 1))


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-pulse-primal", "graded-pulse-primal"])
def test_source_clock_before_during_and_after_pulse(tmp_path, graded):
    sim = model(graded=graded)
    pulse = GaussianPulse(f0=8e9, bandwidth=0.8)
    dt = sim._build_realized_grid().dt
    before = max(1, int((pulse.t0 - pulse.tau) / dt))
    during = max(before + 1, int((pulse.t0 + pulse.tau) / dt))
    after = max(during + 1, int((pulse.t0 + 4 * pulse.tau) / dt))
    total = after + 7
    _, loaded, _ = _restart(tmp_path, sim, total=total,
                            lengths=(before, during - before, after - during, 6, 1))
    assert [c.end for c in loaded.chunks] == [before, during, after, total - 1, total]


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-settling-primal", "graded-settling-primal"])
def test_concrete_run_settling_matches_ordinary(tmp_path, graded):
    sim = model(graded=graded, streaming=True)
    total = 2048
    _, _, final = _restart(tmp_path, sim, total=total, entry="run",
                           lengths=(5, 11, total - 17, 1), compute_s_params=False)
    ordinary = sim.run(n_steps=total, compute_s_params=False)
    assert ordinary.settling_db is not None and np.isfinite(ordinary.settling_db)
    observers.bits(ordinary.settling_db, final.result.settling_db)
    assert digest(final.result.settling_witness) == digest(ordinary.settling_witness)


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform", "graded"])
@pytest.mark.parametrize("durable", [False, True], ids=["memory-streaming-jvp-primal-tangent",
                                                         "disk-streaming-jvp-primal-tangent"])
def test_uniform_and_graded_every_leaf_jvp(tmp_path, graded, durable):
    _restart_jvp(tmp_path if durable else None, parameterized_model(graded, streaming=True),
                 lengths=(1, 5, 11, 7, 12, 1))


@pytest.mark.slow
@pytest.mark.parametrize("lengths", [
    (3, 8, 7, 18, 1), (11, 7, 18, 1), (17, 7, 12, 1), (7, 11, 18, 1),
], ids=[f"graded-n_warmup-{cut}-jvp-primal-tangent" for cut in ("before", "at", "after", "cross")])
def test_warmup(tmp_path, lengths):
    _restart_jvp(tmp_path, parameterized_model(True, streaming=True), lengths=lengths, n_warmup=11)


@pytest.mark.slow
def test_uniform_forced_padding_jvp_primal_tangent(tmp_path):
    with force_pad("aligned"):
        prepared, _ = _restart_jvp(tmp_path, parameterized_model(streaming=True), lengths=(1, 17, 18, 1))
        assert prepared.pad is not None


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-wire-jvp-primal-tangent", "graded-wire-jvp-primal-tangent"])
def test_wire_port_jvp_with_carry_and_time_buffer_comparisons(tmp_path, graded):
    _restart_jvp(tmp_path, parameterized_model(graded, streaming=True, wire=True),
                 lengths=(1, 11, 24, 1), port_s11_freqs=jnp.asarray(FREQUENCIES))


@pytest.mark.slow
@pytest.mark.parametrize("graded,poles", [(True, True), (True, "debye"), (True, "lorentz")],
                         ids=["graded-poles-jvp-primal-tangent", "graded-debye-jvp-primal-tangent",
                              "graded-lorentz-jvp-primal-tangent"])
def test_dispersive_jvp_auxiliaries(tmp_path, graded, poles):
    sim, parameters, direction, request = parameterized_model(graded, poles=poles)
    options = {"checkpoint": False, **request}
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **options)
    boundaries = []
    _jvp_chain(prepared, parameters, direction, (5, 1, 11, 19, 1), directory=tmp_path, boundaries=boundaries)
    assert [c.step for c, _, _, _ in boundaries] == [5, 6, 17, 36, 37]

    def prefix(p, end):
        raw, result, _ = observers.observe(sim, total_steps=end, **options, **p)
        return observers.partition_observation(raw), result.time_series

    for state, tangent, chunks, dots in boundaries:
        primal, derivative = jax.jvp(lambda p: prefix(p, state.step), (parameters,), (direction,))
        for expected, current, pieces in ((primal, state, chunks), (derivative, tangent, dots)):
            outputs = _joined(pieces, "outputs")
            observers.bits(expected, ((current.carry, _joined(pieces, "records")), outputs if graded else outputs[0]))
    for key in ("debye", "lorentz") if poles is True else (poles,):
        assert _nonzero(tangent.carry[key]), key
    _loaded_jvp(tmp_path, sim, prepared, options, parameters, direction)


def _consumer(directory, mode, graded, warmup, *stops):
    """Start a fresh interpreter for each stop, including the last step on both trees."""
    command = [sys.executable, "-m", "tests.unit.resumable.restart_worker",
               str(directory), mode, str(int(graded)), str(warmup)]
    for seed, stop in enumerate((*stops, TOTAL_STEPS - 1, TOTAL_STEPS), 15801):
        process = subprocess.run(command + [str(stop)], capture_output=True, text=True,
                                 check=False, env={**os.environ, "PYTHONHASHSEED": str(seed)})
        assert process.returncode == 0, process.stdout + process.stderr
        if stop < TOTAL_STEPS:
            assert f"SAVED {stop} {mode}" in process.stdout
        elif mode != "simple":
            assert f"FINALIZED {stop} {mode}" in process.stdout


@pytest.mark.slow
@pytest.mark.parametrize("graded", LANES, ids=["uniform-fresh-primal", "graded-fresh-primal"])
def test_fresh_process_restart_and_atomic_recovery(tmp_path, graded):
    sim = model(graded=graded, streaming=True)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False)
    continuation, chunk = rs.advance(prepared, None, rs.initialize(prepared), 11)
    rs.save_segment(tmp_path, prepared, continuation, chunk)
    (tmp_path / "stray-partial.h5").write_bytes(b"incomplete")
    (tmp_path / "manifest-uncommitted.tmp").write_text('{"entries":[')
    _consumer(tmp_path, "primal", graded, 0)
    loaded = rs.load_segment(tmp_path, prepared)
    final = rs.finalize(prepared, loaded.continuation, loaded.chunks)
    _check_primal(sim, prepared, {"checkpoint": False}, loaded.continuation, loaded.chunks, final)


@pytest.mark.slow
@pytest.mark.parametrize("graded,warmup,first_length", [(False, 0, 3), (True, 0, 17), (True, 11, 11)],
                         ids=["uniform-fresh-streaming-jvp-primal-tangent", "graded-fresh-streaming-jvp-primal-tangent",
                              "graded-fresh-streaming-warmup-jvp-primal-tangent"])
def test_jvp_restart_in_fresh_python_process(tmp_path, graded, warmup, first_length):
    sim, parameters, direction, request = parameterized_model(graded, streaming=True)
    options = {"checkpoint": False, **({"n_warmup": warmup} if warmup else {})}
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, **options)
    continuation, tangent = _initial_jvp(prepared, parameters, direction)
    (continuation, chunk), (tangent, chunk_dot) = jax.jvp(
        lambda p, c: rs.advance(prepared, p, c, first_length),
        (parameters, continuation), (direction, tangent))
    rs.save_segment(tmp_path, prepared, continuation, chunk, parameters=parameters,
                    continuation_tangent=tangent, parameter_tangent=direction, chunk_tangent=chunk_dot)
    _consumer(tmp_path, "jvp", graded, warmup, first_length + 5)
    _loaded_jvp(tmp_path, sim, prepared, {**request, **options}, parameters, direction)


@pytest.mark.parametrize("graded,warmup", [(False, 0), (True, 11)],
                         ids=["uniform-fresh-pec-jvp-primal-tangent", "graded-fresh-pec-warmup-jvp-primal-tangent"])
def test_fresh_process_jvp_bit_identity(tmp_path, graded, warmup):
    sim, parameters, direction, request = parameterized_model(graded)
    options = {"checkpoint": False, **request, **({"n_warmup": warmup} if warmup else {})}
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **options)
    _, tangent, _, _ = _jvp_chain(prepared, parameters, direction, (7,), directory=tmp_path)
    assert np.any(np.asarray(tangent.carry["fdtd"].ez))
    _consumer(tmp_path, "simple", graded, warmup)
    loaded = rs.load_segment(tmp_path, prepared, parameters=parameters, parameter_tangent=direction)
    assert loaded.continuation.step == TOTAL_STEPS
    if warmup:
        assert loaded.chunks[1].start < warmup < loaded.chunks[1].end
    series_dot = np.asarray(_loaded_jvp(tmp_path, sim, prepared, options, parameters, direction))
    assert np.all(np.isfinite(series_dot))
    assert np.any(series_dot[warmup:])
    if warmup:
        np.testing.assert_array_equal(series_dot[:warmup], 0)


def test_jitted_finalize_equals_jitted_forward_bit_for_bit(tmp_path):
    sim, parameters, _, request = parameterized_model()
    options = {"checkpoint": False, **request}
    prepared, loaded, _ = _restart(tmp_path, sim, parameters=parameters, lengths=(7, 29, 1), **options)
    assert [(c.start, c.end) for c in loaded.chunks] == [(0, 7), (7, 36), (36, 37)]

    def uninterrupted(p):
        return _package(sim.forward(n_steps=TOTAL_STEPS, **options, **p))

    def resumed(c, chunks):
        return _package(rs.finalize(prepared, c, chunks).result)

    observers.bits(jax.jit(uninterrupted)(parameters), jax.jit(resumed)(loaded.continuation, loaded.chunks))


@pytest.mark.slow
def test_padded_restart(tmp_path):
    with jax.enable_x64():
        subprocess.run([sys.executable, "-m", "tests.unit.resumable.test_delayed_gaussian",
                        str(tmp_path)], check=True)
        options = {"compute_s_params": False, "checkpoint": False}
        prepared = rs.prepare(cavity(), entry="run", total_steps=TOTAL_STEPS, **options)
        state = rs.load_segment(tmp_path, prepared).continuation
        assert state.step == 7
        for length in (12, 17, 1):
            state, chunk = rs.advance(prepared, None, state, length)
            rs.save_segment(tmp_path, prepared, state, chunk)
            loaded = rs.load_segment(tmp_path, prepared)
            state = loaded.continuation
        final = rs.finalize(prepared, state, tmp_path)
        sim = cavity(original=True)
        _check_primal(sim, prepared, options, state, loaded.chunks, final)
        expected = sim.run(n_steps=TOTAL_STEPS, compute_s_params=False)
        assert np.any(np.asarray(expected.time_series))
        observers.bits(expected.state, final.final_fields)
        observers.bits(expected.time_series, final.result.time_series)


@pytest.mark.slow
@pytest.mark.parametrize("graded,streaming,total", [
    (False, True, 13), (False, False, TOTAL_STEPS),
    (False, True, TOTAL_STEPS), (True, True, TOTAL_STEPS),
], ids=["uniform-streaming-short-primal", "uniform-pec-chain-primal",
        "uniform-streaming-chain-primal", "graded-streaming-chain-primal"])
def test_transformed_chain_references(graded, streaming, total):
    """Compare like executions, leaving eager versus jit to the transform tests."""
    sim, parameters, _, request = parameterized_model(graded, streaming=streaming)
    options = {"checkpoint": False, **request}
    prepared = rs.prepare(sim, total_steps=total, parameters=parameters, **options)
    lengths = (12, 1) if total == 13 else (5, 11, 20, 1)

    def uninterrupted(p):
        return _ordinary(sim, prepared, options, p)

    def intervals(p):
        state, chunks, final = chain(prepared, lengths, p)
        return state, chunks, (final.final_fields, _package(final.result))

    _check(prepared, uninterrupted(parameters), *intervals(parameters))
    _check(prepared, jax.jit(uninterrupted)(parameters), *jax.jit(intervals)(parameters))
