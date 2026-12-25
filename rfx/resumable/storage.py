"""Lossless HDF5 files published through one atomically replaced manifest."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from .digest import SCHEMA_VERSION, digest, runtime_binding
from .engine import _validate, parameters_for, validate_chunks, validate_segment_chunk
from .errors import (BindingMismatchError, ChecksumMismatchError, ChunkRangeError,
                     ContinuationStructureError, IncompleteManifestError,
                     ParameterMismatchError, SchemaMismatchError,
                     TangentDirectionMismatchError, UnsupportedOpaqueSourceError)
from .types import Continuation, LoadedSegment, SegmentChunk

if TYPE_CHECKING:
    from .preparation import PreparedSegment

MANIFEST_VERSION = 1
LATEST_CARRY_VERSION = 2
RESTART_ROLES = ("carry", "parameters", "carry_tangent", "parameter_tangent")


def file_checksum(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_tree(path, value):
    """Write dtype, shape and raw bytes with an explicit status for float0."""
    leaves, tree = jax.tree_util.tree_flatten(value)
    with h5py.File(path, "x") as handle:
        handle.attrs["schema"] = SCHEMA_VERSION
        handle.attrs["tree"] = str(tree)
        handle.attrs["count"] = len(leaves)
        group = handle.create_group("leaves")
        for index, leaf in enumerate(leaves):
            array = np.asarray(jax.device_get(leaf))
            target = group.create_group(str(index))
            nondifferentiable = array.dtype == jax.dtypes.float0
            target.attrs["float0"] = nondifferentiable
            target.attrs["dtype"] = "float0" if nondifferentiable else array.dtype.name
            target.attrs["dtype_str"] = array.dtype.str
            target.attrs["shape"] = json.dumps(list(array.shape))
            target.create_dataset("raw", data=np.frombuffer(array.tobytes(order="C"), dtype=np.uint8))
        handle.flush()
    with open(path, "rb") as stream:
        os.fsync(stream.fileno())


def _read_tree(path, template, *, tangent=False):
    expected, tree = jax.tree_util.tree_flatten(template)
    values = []
    try:
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("schema") != SCHEMA_VERSION:
                raise SchemaMismatchError("HDF5 schema differs")
            if handle.attrs.get("tree") != str(tree) or handle.attrs.get("count") != len(expected):
                raise ContinuationStructureError("HDF5 leaf inventory differs from the prepared tree")
            if set(handle["leaves"]) != {str(i) for i in range(len(expected))}:
                raise ContinuationStructureError("HDF5 leaf inventory is incomplete")
            for index, reference in enumerate(expected):
                group = handle["leaves"][str(index)]
                shape = tuple(json.loads(group.attrs["shape"]))
                reference_dtype = np.dtype(reference.dtype) if hasattr(reference, "dtype") else np.asarray(reference).dtype
                nondiff = tangent and not jnp.issubdtype(reference_dtype, np.inexact)
                if bool(group.attrs["float0"]):
                    dtype = jax.dtypes.float0
                else:
                    named_dtype = np.dtype(group.attrs["dtype"])
                    dtype = named_dtype if named_dtype.name == "bfloat16" else np.dtype(group.attrs["dtype_str"])
                    if dtype.name != named_dtype.name:
                        raise ContinuationStructureError("HDF5 dtype descriptors disagree")
                expected_dtype = jax.dtypes.float0 if nondiff else reference_dtype
                if shape != np.shape(reference) or dtype != expected_dtype:
                    raise ContinuationStructureError("HDF5 leaf shape, precision, or nondifferentiable status differs")
                raw = np.asarray(group["raw"], dtype=np.uint8).tobytes()
                if len(raw) != int(np.prod(shape, dtype=np.int64)) * dtype.itemsize:
                    raise ContinuationStructureError("HDF5 leaf raw byte count differs")
                if dtype == jax.dtypes.float0:
                    values.append(np.zeros(shape, dtype=dtype))
                else:
                    values.append(np.frombuffer(raw, dtype=dtype).reshape(shape).copy())
    except (KeyError, OSError, TypeError) as exc:
        raise IncompleteManifestError(f"invalid HDF5 payload {path.name}") from exc
    return jax.tree_util.tree_unflatten(tree, values)


def read_manifest(directory: str | Path) -> dict:
    """Verify the committed ranges, file inventory and all payload checksums."""
    path = Path(directory) / "manifest.json"
    try:
        with path.open() as stream:
            manifest = json.load(stream)
    except (OSError, ValueError) as exc:
        raise IncompleteManifestError("no complete atomically committed manifest") from exc
    required = {"schema", "manifest_version", "binding", "runtime", "parameters",
                "direction", "entries", "completed_steps", "total_steps", "warmup_cut_applied"}
    if not isinstance(manifest, dict) or not required <= set(manifest):
        raise IncompleteManifestError("manifest is incomplete")
    if (manifest["schema"] != SCHEMA_VERSION
            or type(manifest["manifest_version"]) is not int
            or manifest["manifest_version"] not in (MANIFEST_VERSION, LATEST_CARRY_VERSION)):
        raise SchemaMismatchError("manifest schema version differs")
    entries = manifest["entries"]
    if (type(manifest["total_steps"]) is not int or type(manifest["completed_steps"]) is not int
            or type(manifest["warmup_cut_applied"]) is not bool):
        raise IncompleteManifestError("manifest global clocks and phase have invalid types")
    if not isinstance(entries, list) or not entries:
        raise IncompleteManifestError("manifest contains no committed segments")
    cursor = 0
    filenames = set()
    for entry in entries:
        if not isinstance(entry, dict) or not {"start", "end", "files", "has_tangents"} <= set(entry):
            raise IncompleteManifestError("segment entry is incomplete")
        if type(entry["has_tangents"]) is not bool or entry["has_tangents"] != (manifest["direction"] is not None):
            raise IncompleteManifestError("manifest tangent coverage is inconsistent")
        if (type(entry["start"]) is not int or type(entry["end"]) is not int
                or entry["start"] != cursor or not cursor < entry["end"] <= manifest["total_steps"]):
            raise ChunkRangeError("manifest contains a gap, overlap, nonzero start, or out-of-range chunk")
        cursor = entry["end"]
        expected_files = {"chunk", "chunk_tangent"} if entry["has_tangents"] else {"chunk"}
        if manifest["manifest_version"] == MANIFEST_VERSION or entry is entries[-1]:
            expected_files.update(("carry", "parameters"))
            if entry["has_tangents"]:
                expected_files.update(("carry_tangent", "parameter_tangent"))
        if not isinstance(entry["files"], dict) or set(entry["files"]) != expected_files:
            raise IncompleteManifestError("manifest payload inventory is incomplete")
        for info in entry["files"].values():
            if not isinstance(info, dict) or set(info) != {"name", "sha256"}:
                raise IncompleteManifestError("payload checksum declaration is incomplete")
            name = info["name"]
            if not isinstance(name, str) or Path(name).name != name or name in filenames:
                raise IncompleteManifestError("payload names must be distinct local filenames")
            filenames.add(name)
            path = Path(directory) / name
            if not path.is_file():
                raise IncompleteManifestError(f"referenced payload is missing: {name}")
            if file_checksum(path) != info["sha256"]:
                raise ChecksumMismatchError(f"payload checksum differs: {name}")
    if cursor != manifest["completed_steps"]:
        raise IncompleteManifestError("manifest completion cursor differs from committed ranges")
    return manifest


def _verified_runtime(prepared):
    if digest(prepared.descriptor) != prepared.binding:
        raise BindingMismatchError("prepared model or measurement content was mutated")
    runtime = runtime_binding()
    if runtime != prepared.descriptor["runtime"]:
        raise BindingMismatchError("runtime changed after preparation")
    return runtime


def _validate_binding(manifest, prepared, parameters, parameter_tangent):
    if manifest["runtime"] != _verified_runtime(prepared):
        raise BindingMismatchError("manifest runtime differs in source, versions, hardware or arithmetic settings")
    if manifest["binding"] != prepared.binding:
        raise BindingMismatchError("manifest binding differs: model, grid, or measurement source/nodes changed")
    if manifest["total_steps"] != prepared.total_steps:
        raise BindingMismatchError("fixed total_steps changed")
    if manifest["parameters"] != digest(parameters):
        raise ParameterMismatchError("concrete parameter values changed")
    direction = None if parameter_tangent is None else digest(parameter_tangent)
    if manifest["direction"] != direction:
        raise TangentDirectionMismatchError("concrete tangent direction changed or was omitted")
    if bool(manifest["warmup_cut_applied"]) != (manifest["completed_steps"] >= prepared.n_warmup):
        raise IncompleteManifestError("warmup phase does not match the global cursor")


def _validate_tangent(primal, tangent, label):
    primals, tree = jax.tree_util.tree_flatten(primal)
    tangents, tangent_tree = jax.tree_util.tree_flatten(tangent)
    if str(tree) != str(tangent_tree):
        raise ContinuationStructureError(f"{label} tangent tree differs")
    for p, t in zip(primals, tangents, strict=True):
        dtype = np.asarray(p).dtype
        expected = dtype if jnp.issubdtype(dtype, np.inexact) else jax.dtypes.float0
        if np.shape(p) != np.shape(t) or np.asarray(t).dtype != expected:
            raise ContinuationStructureError(f"{label} tangent dtype or float0 status differs")


def _retire_restart_files(root, entries):
    """Only retire files created alongside the committed chunk in this directory."""
    retired = []
    for entry in entries:
        files = entry["files"]
        if "carry" not in files:
            continue
        prefix = files["chunk"]["name"].removesuffix("-chunk.h5")
        if not re.fullmatch(f"segment-{entry['start']}-{entry['end']}-[0-9a-f]{{32}}", prefix):
            raise IncompleteManifestError("cannot prune an unrecognized segment name")
        for role in RESTART_ROLES:
            if role in files:
                name = files.pop(role)["name"]
                if name != f"{prefix}-{role}.h5":
                    raise IncompleteManifestError("cannot prune an unrelated restart file")
                retired.append(root / name)
    return retired


def save_segment(
    directory: str | Path,
    prepared: PreparedSegment,
    continuation: Continuation,
    segment_chunk: SegmentChunk,
    *,
    parameters: object = None,
    continuation_tangent: Continuation | None = None,
    parameter_tangent: object = None,
    chunk_tangent: SegmentChunk | None = None,
    keep_latest_carry: bool | None = None,
) -> dict:
    """Publish a durable segment, optionally retaining only the last restart state.

    None preserves the directory policy (full history for new directories).
    True also retires earlier checkpoints when converting a full directory.
    """
    if keep_latest_carry is not None and type(keep_latest_carry) is not bool:
        raise TypeError("keep_latest_carry must be a bool or None")
    _validate(prepared, continuation)
    params = parameters_for(prepared, parameters if parameters is not None else continuation.parameters)
    if digest(params) != digest(continuation.parameters):
        raise ParameterMismatchError("saved parameters differ from the continuation")
    if prepared.opaque_sources:
        raise UnsupportedOpaqueSourceError(f"durable save cannot verify opaque callable recipes: {prepared.opaque_sources}")
    present = (continuation_tangent is not None, parameter_tangent is not None, chunk_tangent is not None)
    if any(present) and not all(present):
        raise ContinuationStructureError("carry, chunk and parameter tangents must be committed together")
    if continuation_tangent is not None and chunk_tangent is not None:
        _validate_tangent(continuation, continuation_tangent, "continuation")
        _validate_tangent(segment_chunk, chunk_tangent, "chunk")
        _validate_tangent(params, parameter_tangent, "parameter")
        if digest(continuation_tangent.parameters) != digest(parameter_tangent):
            raise TangentDirectionMismatchError("continuation parameter tangent differs from the saved direction")
    if (type(segment_chunk.start) is not int or type(segment_chunk.end) is not int
            or not 0 <= segment_chunk.start < segment_chunk.end == continuation.step):
        raise ChunkRangeError("chunk must be a positive interval ending at the continuation step")
    validate_segment_chunk(prepared, segment_chunk)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        manifest = read_manifest(root)
        _validate_binding(manifest, prepared, params, parameter_tangent)
        if manifest["completed_steps"] != segment_chunk.start:
            raise ChunkRangeError("new segment must start at the last atomic commit")
    else:
        if segment_chunk.start != 0:
            raise ChunkRangeError("the first committed chunk must start at zero")
        manifest = {
            "schema": SCHEMA_VERSION, "manifest_version": MANIFEST_VERSION,
            "binding": prepared.binding, "runtime": _verified_runtime(prepared),
            "parameters": digest(params),
            "direction": None if parameter_tangent is None else digest(parameter_tangent),
            "total_steps": prepared.total_steps, "entries": [],
        }
    latest = manifest["manifest_version"] == LATEST_CARRY_VERSION
    if latest and keep_latest_carry is False:
        raise ValueError("pruned carry history cannot be restored")
    retired: list[Path] = []
    if latest or keep_latest_carry:
        retired = _retire_restart_files(root, manifest["entries"])
        manifest["manifest_version"] = LATEST_CARRY_VERSION
    token = uuid.uuid4().hex
    values = {"carry": continuation.carry, "chunk": (segment_chunk.records, segment_chunk.outputs), "parameters": params}
    if continuation_tangent is not None and chunk_tangent is not None:
        values.update(carry_tangent=continuation_tangent.carry,
                      chunk_tangent=(chunk_tangent.records, chunk_tangent.outputs), parameter_tangent=parameter_tangent)
    files = {}
    for role, value in values.items():
        name = f"segment-{segment_chunk.start}-{segment_chunk.end}-{token}-{role}.h5"
        path = root / name
        _write_tree(path, value)
        files[role] = {"name": name, "sha256": file_checksum(path)}
    _fsync_directory(root)
    entry = {"start": segment_chunk.start, "end": segment_chunk.end, "files": files, "has_tangents": all(present)}
    manifest = {**manifest, "entries": [*manifest["entries"], entry],
                "completed_steps": continuation.step, "warmup_cut_applied": continuation.warmup_cut_applied}
    temporary = root / f"manifest-{token}.tmp"
    with temporary.open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, root / "manifest.json")
    _fsync_directory(root)
    for path in retired:
        try:
            path.unlink()
        except OSError as exc:
            warnings.warn(f"segment committed but obsolete payload remains: {exc}", RuntimeWarning)
    if retired:
        _fsync_directory(root)
    return manifest


def load_segment(
    directory: str | Path,
    prepared: PreparedSegment,
    *,
    parameters: object = None,
    parameter_tangent: object = None,
) -> LoadedSegment:
    """Validate every committed checksum and binding before reading arrays."""
    params = parameters_for(prepared, parameters)
    manifest = read_manifest(directory)
    _validate_binding(manifest, prepared, params, parameter_tangent)
    return _load_payloads(Path(directory), prepared, params, parameter_tangent, manifest)


def _load_payloads(root, prepared, params, parameter_tangent, manifest):
    chunks, tangent_chunks = [], []
    carry = tangent_carry = None
    for entry in manifest["entries"]:
        files = entry["files"]

        def path(role):
            return root / files[role]["name"]

        if "carry" in files:
            stored_params = _read_tree(path("parameters"), params)
            if digest(stored_params) != digest(params):
                raise ParameterMismatchError("payload parameter values differ")
            carry = _read_tree(path("carry"), prepared.initial_carry)
        length = entry["end"] - entry["start"]
        shapes = jax.tree_util.tree_map(
            lambda a: jax.ShapeDtypeStruct((length,) + a.shape[1:], a.dtype),
            (prepared.record_template, prepared.output_template),
        )
        records, outputs = _read_tree(path("chunk"), shapes)
        chunks.append(SegmentChunk(records, outputs, entry["start"], entry["end"]))
        if entry["has_tangents"]:
            if "carry_tangent" in files:
                stored_direction = _read_tree(path("parameter_tangent"), params, tangent=True)
                if digest(stored_direction) != manifest["direction"]:
                    raise TangentDirectionMismatchError("payload tangent direction differs")
                tangent_carry = _read_tree(path("carry_tangent"), prepared.initial_carry, tangent=True)
            r_dot, o_dot = _read_tree(path("chunk_tangent"), shapes, tangent=True)
            tangent_chunks.append(SegmentChunk(r_dot, o_dot, entry["start"], entry["end"]))
    if carry is None:
        raise IncompleteManifestError("missing restart state")
    continuation = Continuation(carry, params, manifest["completed_steps"],
                                manifest["warmup_cut_applied"], prepared.binding)
    _validate(prepared, continuation)
    validate_chunks(chunks, end=continuation.step, total_steps=prepared.total_steps)
    tangent = None if tangent_carry is None else Continuation(
        tangent_carry, parameter_tangent, continuation.step,
        continuation.warmup_cut_applied, prepared.binding,
    )
    return LoadedSegment(continuation, tuple(chunks), tangent, parameter_tangent,
                         tuple(tangent_chunks) if tangent_chunks else None, manifest)


def load_for_finalize(directory, prepared, *, parameters):
    manifest = read_manifest(directory)
    direction = None
    if manifest["direction"] is not None:
        info = manifest["entries"][-1]["files"]["parameter_tangent"]
        direction = _read_tree(Path(directory) / info["name"], parameters, tangent=True)
        if digest(direction) != manifest["direction"]:
            raise TangentDirectionMismatchError("committed tangent direction differs")
    params = parameters_for(prepared, parameters)
    _validate_binding(manifest, prepared, params, direction)
    return _load_payloads(Path(directory), prepared, params, direction, manifest)
