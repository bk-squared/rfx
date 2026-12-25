"""Interval checkpoints for fixed-length single-device simulations."""

from .waveforms import DelayedGaussianPulse, TableWaveform
from .digest import SCHEMA_VERSION
from .engine import advance, finalize, initialize
from .errors import (BindingMismatchError, ChecksumMismatchError, ChunkRangeError,
                     ContinuationStructureError, IncompleteManifestError,
                     ParameterMismatchError, SchemaMismatchError, SegmentError,
                     TangentDirectionMismatchError, UnsupportedContinuationLeafError,
                     UnsupportedDynamicLeafError, UnsupportedLaneError,
                     UnsupportedOpaqueSourceError, UnsupportedOwnerError,
                     UnsupportedPersistedVJPError)
from .preparation import PreparedSegment, prepare
from .storage import load_segment, read_manifest, save_segment
from .types import Continuation, LoadedSegment, SegmentChunk, SegmentFinalResult


__all__ = [
    "DelayedGaussianPulse",
    "TableWaveform",
    "SCHEMA_VERSION",
    "advance",
    "finalize",
    "initialize",
    "BindingMismatchError",
    "ChecksumMismatchError",
    "ChunkRangeError",
    "ContinuationStructureError",
    "IncompleteManifestError",
    "ParameterMismatchError",
    "SchemaMismatchError",
    "SegmentError",
    "TangentDirectionMismatchError",
    "UnsupportedContinuationLeafError",
    "UnsupportedDynamicLeafError",
    "UnsupportedLaneError",
    "UnsupportedOpaqueSourceError",
    "UnsupportedOwnerError",
    "UnsupportedPersistedVJPError",
    "PreparedSegment",
    "prepare",
    "load_segment",
    "read_manifest",
    "save_segment",
    "Continuation",
    "LoadedSegment",
    "SegmentChunk",
    "SegmentFinalResult",
]
