"""Durable inputs for jitted finalization."""

import rfx.resumable as rs

from .fixtures import TOTAL_STEPS, parameterized_model


def test_packaging_checkpoint_ranges(tmp_path):
    sim, parameters, _, request = parameterized_model()
    options = {"checkpoint": False, **request}
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **options)
    continuation = rs.initialize(prepared, parameters)
    for length in (7, 30):
        continuation, chunk = rs.advance(prepared, parameters, continuation, length)
        rs.save_segment(tmp_path, prepared, continuation, chunk, parameters=parameters)
        continuation = rs.load_segment(tmp_path, prepared, parameters=parameters).continuation
    loaded = rs.load_segment(tmp_path, prepared, parameters=parameters)
    assert [(c.start, c.end) for c in loaded.chunks] == [(0, 7), (7, TOTAL_STEPS)]
