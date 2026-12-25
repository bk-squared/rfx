"""JAX PyTrees with static global ranges and dynamic physical leaves."""

from dataclasses import dataclass

import jax


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Continuation:
    """State and parameter values at a global time-step boundary."""

    carry: dict
    parameters: object
    step: int
    warmup_cut_applied: bool
    binding: str

    def tree_flatten(self):
        return (self.carry, self.parameters), (self.step, self.warmup_cut_applied, self.binding)

    @classmethod
    def tree_unflatten(cls, static, leaves):
        return cls(*leaves, *static)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SegmentChunk:
    """Measurement records and scan outputs for the half-open interval [start, end)."""

    records: dict
    outputs: object
    start: int
    end: int

    def tree_flatten(self):
        return (self.records, self.outputs), (self.start, self.end)

    @classmethod
    def tree_unflatten(cls, static, leaves):
        return cls(*leaves, *static)


@dataclass(frozen=True)
class SegmentFinalResult:
    """Physical final fields, restart state and the ordinary entry result."""

    final_fields: object
    continuation: Continuation
    result: object


@dataclass(frozen=True)
class LoadedSegment:
    """Saved state and complete measurement history, with optional JVP tangents."""

    continuation: Continuation
    chunks: tuple[SegmentChunk, ...]
    continuation_tangent: Continuation | None = None
    parameter_tangent: object = None
    chunk_tangents: tuple[SegmentChunk, ...] | None = None
    manifest: dict | None = None
