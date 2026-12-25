"""Fresh-process continuation consumer, run with the same interpreter as the writer."""

import sys

import jax

from rfx.resumable import advance, finalize, load_segment, prepare, save_segment

from . import observers
from .fixtures import TOTAL_STEPS, model, parameterized_model


def main():
    directory, mode, graded, warmup = sys.argv[1:5]
    stop = int(sys.argv[5]) if len(sys.argv) > 5 else TOTAL_STEPS
    graded, warmup = bool(int(graded)), int(warmup)
    if mode in ("jvp", "simple"):
        sim, parameters, direction, request = parameterized_model(graded, streaming=mode == "jvp")
    else:
        request = {}
        sim, parameters, direction = model(graded=graded, streaming=True), None, None
    options = {**request, "checkpoint": False, **({"n_warmup": warmup} if warmup else {})}
    prepared = prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **options)
    loaded = load_segment(directory, prepared, parameters=parameters, parameter_tangent=direction)
    continuation, tangent = loaded.continuation, loaded.continuation_tangent
    for length in (5, 11, 37, 1):
        if continuation.step >= stop:
            break
        remaining = stop - continuation.step
        if stop == TOTAL_STEPS and remaining > 1:
            remaining -= 1
        length = min(length, remaining)
        if direction is not None:
            (continuation, chunk), (tangent, chunk_tangent) = jax.jvp(
                lambda p, c: advance(prepared, p, c, length),
                (parameters, continuation), (direction, tangent))
            save_segment(directory, prepared, continuation, chunk, parameters=parameters,
                         continuation_tangent=tangent, parameter_tangent=direction, chunk_tangent=chunk_tangent)
        else:
            continuation, chunk = advance(prepared, parameters, continuation, length)
            save_segment(directory, prepared, continuation, chunk, parameters=parameters)
    loaded = load_segment(directory, prepared, parameters=parameters, parameter_tangent=direction)
    if stop < TOTAL_STEPS:
        assert loaded.continuation.step == stop
        print(f"SAVED {stop} {mode}")
        return
    final = finalize(prepared, loaded.continuation, loaded.chunks)
    assert int(final.final_fields.step) == TOTAL_STEPS
    from .test_resumable_bits_against_ordinary import _joined, _loaded_jvp, _package

    if direction is not None:
        _loaded_jvp(directory, sim, prepared, options, parameters, direction)
        if mode == "simple":
            return
    else:
        raw, result, pad = observers.observe(sim, total_steps=TOTAL_STEPS, **options)
        observers.bits(observers.partition_observation(raw),
                       (loaded.continuation.carry, _joined(loaded.chunks, "records")))
        outputs = result.time_series if graded else (result.time_series,)
        observers.bits(outputs, _joined(loaded.chunks, "outputs"))
        observers.bits(observers.normalize_uniform(raw, pad)["fdtd"], final.final_fields)
        observers.bits(_package(result), _package(final.result))
    print(f"FINALIZED {int(final.final_fields.step)} {mode}")


if __name__ == "__main__":
    main()
