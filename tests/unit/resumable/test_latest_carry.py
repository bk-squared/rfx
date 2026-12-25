"""Bounded restart payloads and durable publication under interruption."""

import json

import jax
import pytest

import rfx.resumable as rs
from rfx.resumable import storage
from .fixtures import TOTAL_STEPS, model, parameterized_model
from .observers import bits


@pytest.mark.slow
def test_convert_full_history_and_resume(tmp_path):
    prepared = rs.prepare(model(streaming=True), total_steps=TOTAL_STEPS, checkpoint=False)
    state = rs.initialize(prepared)
    for _ in range(2):
        state, chunk = rs.advance(prepared, None, state, 9)
        rs.save_segment(tmp_path, prepared, state, chunk)
    assert len(list(tmp_path.glob("*-carry.h5"))) == 2
    state, chunk = rs.advance(prepared, None, state, 9)
    rs.save_segment(tmp_path, prepared, state, chunk, keep_latest_carry=True)
    loaded = rs.load_segment(tmp_path, prepared)
    state, chunk = rs.advance(prepared, None, loaded.continuation, 10)
    rs.save_segment(tmp_path, prepared, state, chunk)
    assert len(list(tmp_path.glob("*-carry.h5"))) == 1
    assert len(list(tmp_path.glob("*-parameters.h5"))) == 1
    assert len(list(tmp_path.glob("*-chunk.h5"))) == 4
    final = rs.finalize(prepared, state, tmp_path)
    reference, whole = rs.advance(prepared, None, rs.initialize(prepared), TOTAL_STEPS)
    bits(reference.carry, final.continuation.carry)
    bits(rs.finalize(prepared, reference, [whole]).result.time_series, final.result.time_series)
    first = loaded.manifest["entries"][0]["files"]["chunk"]
    with (tmp_path / first["name"]).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(rs.ChecksumMismatchError):
        rs.load_segment(tmp_path, prepared)


@pytest.mark.slow
def test_failed_replace_preserves_previous_restart(tmp_path, monkeypatch):
    prepared = rs.prepare(model(), total_steps=TOTAL_STEPS, checkpoint=False)
    state, chunk = rs.advance(prepared, None, rs.initialize(prepared), 11)
    rs.save_segment(tmp_path, prepared, state, chunk, keep_latest_carry=True)
    following, piece = rs.advance(prepared, None, state, 11)

    def interrupt(source, target):
        raise OSError("interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            rs.save_segment(tmp_path, prepared, following, piece)
    loaded = rs.load_segment(tmp_path, prepared)
    assert loaded.continuation.step == 11
    bits(state.carry, loaded.continuation.carry)
    manifest = rs.save_segment(tmp_path, prepared, following, piece)
    del manifest["entries"][-1]["files"]["carry"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(rs.IncompleteManifestError):
        rs.load_segment(tmp_path, prepared)


@pytest.mark.slow
def test_latest_jvp_restart_matches_full_history(tmp_path):
    sim, params, direction, options = parameterized_model(streaming=True)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=params, checkpoint=False, **options)
    runs = []
    for latest in (False, True):
        folder = tmp_path / str(latest)
        state, dot = jax.jvp(lambda p: rs.initialize(prepared, p), (params,), (direction,))
        for size in (12, 12, 13):
            (state, chunk), (dot, chunk_dot) = jax.jvp(
                lambda p, c: rs.advance(prepared, p, c, size), (params, state), (direction, dot))
            rs.save_segment(folder, prepared, state, chunk, keep_latest_carry=latest,
                            continuation_tangent=dot, parameter_tangent=direction, chunk_tangent=chunk_dot)
            loaded = rs.load_segment(folder, prepared, parameter_tangent=direction)
            state, dot = loaded.continuation, loaded.continuation_tangent
        final = rs.finalize(prepared, state, folder)
        runs.append((state, dot, loaded.chunks, loaded.chunk_tangents, final.result.time_series))
    bits(*runs)
    assert len(list(folder.glob("*-carry_tangent.h5"))) == 1
    assert len(list(folder.glob("*-parameter_tangent.h5"))) == 1
    assert len(list(folder.glob("*-chunk_tangent.h5"))) == 3


@pytest.mark.slow
def test_same_length_continues_without_retracing():
    prepared = rs.prepare(model(), total_steps=36, checkpoint=False)
    state, first = rs.advance(prepared, None, rs.initialize(prepared), 12)
    state, second = rs.advance(prepared, None, state, 12)
    with jax.no_tracing():
        state, third = rs.advance(prepared, None, state, 12)
    final = rs.finalize(prepared, state, [first, second, third])
    expected, whole = rs.advance(prepared, None, rs.initialize(prepared), 36)
    bits(expected.carry, state.carry)
    bits(rs.finalize(prepared, expected, [whole]).result.time_series, final.result.time_series)
