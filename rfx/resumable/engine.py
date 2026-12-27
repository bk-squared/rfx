"""Shared global-index continuation and reporting-only finalization."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from os import PathLike

import jax
import jax.numpy as jnp
import numpy as np

from rfx.stepping.segments import advance_interval

from .digest import digest, normalize_parameters, structure, traced, validate_structure
from .errors import (
    BindingMismatchError, ChunkRangeError, ContinuationStructureError,
    ParameterMismatchError, UnsupportedContinuationLeafError, UnsupportedPersistedVJPError,
)
from .inventory import PERSISTED, concatenate, rehydrate, split
from .objects import array_template, restore_template
from .preparation import PreparedSegment
from .types import Continuation, SegmentChunk, SegmentFinalResult


def parameters_for(prepared, parameters):
    parameters = prepared.default_parameters if parameters is None else normalize_parameters(parameters)
    validate_structure(parameters, prepared.parameter_structure, "parameters")
    return parameters


def initialize(prepared: PreparedSegment, parameters: dict | None = None) -> Continuation:
    """Bind the initial fields and material parameters at global step zero."""
    params = parameters_for(prepared, parameters)
    _, full, _ = prepared.bind_operands(params)
    carry, _ = split(full)
    return Continuation(carry, params, 0, prepared.n_warmup == 0, prepared.binding)


def _persisted_identity(value):
    """Use an identity primitive whose reverse transpose explicitly refuses."""
    if not isinstance(value, (jax.Array, jax.core.Tracer)):
        return value
    dtype = value.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        return value
    return _boundary_primitive().bind(value)


@cache
def _boundary_primitive():
    from jax.extend import core
    from jax.interpreters import ad, batching, mlir
    primitive = core.Primitive("resumable_persisted_boundary")
    primitive.def_impl(lambda x: x)
    primitive.def_abstract_eval(lambda x: x)
    mlir.register_lowering(primitive, lambda ctx, x: [x])

    def jvp(primals, tangents):
        tangent = tangents[0]
        return primitive.bind(primals[0]), tangent if isinstance(tangent, ad.Zero) else primitive.bind(tangent)

    def transpose(cotangent, value):
        raise UnsupportedPersistedVJPError(
            "Reverse mode (VJP, jax.grad) is refused for resumable segments. "
            "Forward mode (JVP) continues across segments.")

    ad.primitive_jvps[primitive] = jvp
    ad.primitive_transposes[primitive] = transpose
    batching.primitive_batchers[primitive] = lambda args, axes: (primitive.bind(args[0]), axes[0])
    return primitive


def _validate(prepared, continuation):
    unknown = set(continuation.carry) - PERSISTED
    if unknown:
        raise UnsupportedContinuationLeafError(f"unclassified persisted carry keys: {sorted(unknown)}")
    if continuation.binding != prepared.binding:
        raise BindingMismatchError("continuation belongs to another model or plan")
    if not 0 <= continuation.step <= prepared.total_steps:
        raise ChunkRangeError("continuation global step is outside the solve")
    expected_cut = continuation.step >= prepared.n_warmup
    if continuation.warmup_cut_applied != expected_cut:
        raise ContinuationStructureError("warmup phase does not match the global step")
    if structure(continuation.carry) != prepared.carry_structure:
        raise ContinuationStructureError("carry tree, dtype, or shape changed; a required leaf may be missing")
    clock = continuation.carry["fdtd"].step
    if not traced(clock) and int(np.asarray(clock)) != continuation.step:
        raise ContinuationStructureError("field clock differs from the continuation global step")


def advance(
    prepared: PreparedSegment, parameters: dict | None, continuation: Continuation,
    segment_steps: int,
) -> tuple[Continuation, SegmentChunk]:
    """Execute a positive clamped global slice with zero record scratch.

    Parameter value equality is enforced at concrete in-memory boundaries and
    durable save/load. It is skipped under JAX tracing; callers must use the
    same parameter values throughout a traced chain.
    """
    _validate(prepared, continuation)
    params = parameters_for(prepared, parameters)
    if not traced((params, continuation.parameters)) and digest(params) != digest(continuation.parameters):
        raise ParameterMismatchError("parameters changed across an in-memory continuation boundary")
    if isinstance(segment_steps, bool) or not isinstance(segment_steps, int) or segment_steps <= 0:
        raise ChunkRangeError("segment_steps must be a positive static Python integer")
    start = continuation.step
    end = min(start + segment_steps, prepared.total_steps)
    if end <= start:
        raise ChunkRangeError("continuation is already complete")
    state, records, outputs = advance_interval(prepared, params, continuation.carry, start, end)
    next_continuation = Continuation(state, params, end, end >= prepared.n_warmup, prepared.binding)
    result = next_continuation, SegmentChunk(records, outputs, start, end)
    return jax.tree_util.tree_map(_persisted_identity, result)


def validate_chunks(chunks, *, end, total_steps, require_complete=False):
    cursor = 0
    if not chunks:
        raise ChunkRangeError("a nonempty zero-start chunk sequence is required")
    for chunk in chunks:
        if chunk.start != cursor or not chunk.start < chunk.end <= total_steps:
            raise ChunkRangeError("chunk ranges must be ordered, gap-free, disjoint, and in range")
        for leaf in jax.tree_util.tree_leaves((chunk.records, chunk.outputs)):
            if leaf.shape[0] != chunk.end - chunk.start:
                raise ChunkRangeError("chunk array length differs from its half-open range")
        cursor = chunk.end
    if cursor != end or (require_complete and cursor != total_steps):
        raise ChunkRangeError("chunk sequence does not cover the requested complete interval")


def validate_segment_chunk(prepared, chunk):
    length = chunk.end - chunk.start
    for label, value, template in (("record", chunk.records, prepared.record_template),
                                   ("scan output", chunk.outputs, prepared.output_template)):
        expected = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct((length,) + a.shape[1:], a.dtype), template)
        if structure(value) != structure(expected):
            raise ContinuationStructureError(f"segment {label} leaf inventory, shape, or dtype differs")


def finalize(
    prepared: PreparedSegment, continuation: Continuation,
    manifest_or_chunks: str | PathLike | Iterable[SegmentChunk],
) -> SegmentFinalResult:
    """Assemble the ordinary result from complete, ordered records without replay."""
    _validate(prepared, continuation)
    if isinstance(manifest_or_chunks, (str, PathLike)):
        from .storage import load_for_finalize
        loaded = load_for_finalize(manifest_or_chunks, prepared, parameters=continuation.parameters)
        if digest(loaded.continuation.carry) != digest(continuation.carry):
            raise BindingMismatchError("final carry differs from the manifest commit")
        chunks = loaded.chunks
    else:
        chunks = tuple(manifest_or_chunks)
    if continuation.step != prepared.total_steps:
        raise ChunkRangeError("finalize requires the complete fixed-length solve")
    validate_chunks(chunks, end=continuation.step, total_steps=prepared.total_steps, require_complete=True)
    for chunk in chunks:
        validate_segment_chunk(prepared, chunk)
    records = concatenate(tuple(c.records for c in chunks))
    outputs = concatenate(tuple(c.outputs for c in chunks))
    continuation, records, outputs = jax.tree_util.tree_map(
        _persisted_identity, (continuation, records, outputs))
    state, params = continuation.carry, continuation.parameters
    full = rehydrate(state, records)
    if prepared.pad is not None:
        from rfx.stepping.vector_pad import unpad_carry
        physical = unpad_carry(full, prepared.pad)
    else:
        physical = full
    result = prepared.pack_result(params, physical, outputs)
    fields = physical["fdtd"]
    arrays, template = array_template((fields, result))
    fields, result = restore_template(template, jax.tree_util.tree_map(_persisted_identity, arrays))
    return SegmentFinalResult(fields, continuation, result)
