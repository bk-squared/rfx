"""Batch simulation and parameter sweep utilities for ML data generation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import json
import platform
from pathlib import Path
import sys
import time
import warnings
from typing import Callable, Any

import jax
import numpy as np

from rfx.errors import ConfigurationWarning


BATCH_MANIFEST_SCHEMA = "rfx-batch-manifest-v1"


@dataclass(frozen=True)
class BatchCaseResult:
    """Result record returned by :func:`run_batch_with_manifest`.

    ``result`` is ``None`` for cases skipped through resume.
    """

    case_id: str
    params: dict[str, Any]
    status: str
    metrics: dict[str, Any]
    artifacts: dict[str, str]
    result: Any = None
    error: str | None = None
    skipped: bool = False


class ParameterSweep:
    """Define a multi-dimensional parameter sweep.

    Parameters are given as keyword arguments, each mapping to an array
    of values.  The sweep iterates over the full Cartesian product.

    Example
    -------
    >>> sweep = ParameterSweep(width=[0.01, 0.02], eps_r=[2.0, 4.0])
    >>> sweep.total
    4
    >>> list(sweep.combinations())
    [{'width': 0.01, 'eps_r': 2.0}, {'width': 0.01, 'eps_r': 4.0}, ...]
    """

    def __init__(self, **params):
        self._keys = list(params.keys())
        self._values = [np.asarray(v).ravel() for v in params.values()]

    @property
    def keys(self) -> list[str]:
        return list(self._keys)

    @property
    def total(self) -> int:
        n = 1
        for v in self._values:
            n *= len(v)
        return n

    def combinations(self):
        """Iterate over all parameter combinations as dicts."""
        for combo in itertools.product(*self._values):
            yield dict(zip(self._keys, [_jsonable(c) for c in combo]))


def _jsonable(value: Any, *, run_setting: bool = False) -> Any:
    """Convert common NumPy/JAX-ish values into deterministic JSON values."""
    if run_setting and isinstance(value, jax.Array):
        data = value
        if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
            data = jax.random.key_data(value)
        host = np.asarray(jax.device_get(data))
        return {
            "jax_array_sha256": hashlib.sha256(host.tobytes()).hexdigest(),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "weak_type": bool(getattr(value, "weak_type", False)),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {
            str(k): _jsonable(value[k], run_setting=run_setting) for k in sorted(value)
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, run_setting=run_setting) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def case_id_from_params(params: dict[str, Any], *, prefix: str = "case") -> str:
    """Return a stable, compact case id for a parameter dictionary."""
    canonical = json.dumps(_jsonable(params), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _json_digest(value: Any, *, length: int = 16) -> str:
    canonical = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def _run_fingerprint(run_kwargs: dict[str, Any], user_fingerprint: str | None) -> str:
    """Return a stable cache-validity token for run settings."""
    payload = {
        "run_kwargs": _jsonable(run_kwargs),
        "user_fingerprint": user_fingerprint,
    }
    return _json_digest(payload)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _environment_metadata(rfx_version: str) -> dict[str, Any]:
    """Return lightweight host metadata for the latest invocation."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "rfx_version": rfx_version,
    }


def _status_counts_from_records(cases: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in cases.values():
        if not isinstance(record, dict):
            status = "unknown"
        else:
            status = str(record.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def _status_counts_from_results(results: list[BatchCaseResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return dict(sorted(counts.items()))


def _refresh_manifest_summary(manifest: dict[str, Any]) -> None:
    """Update top-level manifest summary counts in-place."""
    cases = manifest.setdefault("cases", {})
    stored = _status_counts_from_records(cases)
    run = manifest.get("last_run", {})
    visits = run.get("visits")
    run_status = run.get("status")
    progress_known = visits is not None or (
        run_status != "running" and "result_status_counts" in run
    )
    failed_ids = []
    if visits is not None:
        counts: Counter[str] = Counter()
        for visit in visits:
            case_id = visit["case_id"]
            record = cases.get(case_id)
            if not isinstance(record, dict) or record.get("run_fingerprint") != run["run_fingerprint"]:
                continue
            status = visit["status"]
            counts[status] += 1
            if status == "failed":
                failed_ids.append(case_id)
    elif progress_known:
        counts = Counter(run["result_status_counts"])
    else:
        counts = Counter()
    if "skipped" in counts:
        counts["completed"] += counts.pop("skipped")
    case_count = sum(counts.values())
    expected_total = manifest.get("sweep", {}).get("total")
    if run_status in ("running", "failed") or counts["failed"]:
        complete: bool | None = False
    elif visits is None:
        complete = None
    else:
        complete = run_status == "completed" and case_count == expected_total == counts["completed"]
    manifest["summary"] = {
        "case_count": case_count if progress_known else None,
        "stored_case_count": len(cases),
        "stored_status_counts": stored,
        "last_run_status": run_status,
        "expected_total": expected_total,
        "status_counts": dict(sorted(counts.items())),
        "completed_case_count": counts["completed"] if progress_known else None,
        "failed_case_count": counts["failed"] if progress_known else None,
        "running_case_count": counts["running"] if progress_known else None,
        "failed_case_ids": sorted(failed_ids),
        "all_cases_completed": complete,
    }


def summarize_batch_manifest(
    manifest_or_path: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    """Return an inspectable status summary for a batch manifest.

    ``manifest_or_path`` may be a manifest dictionary or a path to a manifest
    JSON file.  The returned summary is detached from the input so callers can
    use it for reports without mutating the manifest.

    Counts describe the latest run. Validated skips count as completed.
    ``stored_status_counts`` covers all retained case IDs, including cases
    outside the latest sweep. If a process is killed while ``last_run.status``
    is ``running``, the summary stays incomplete until a new run finishes.

    Manifests from 2.3.1 and earlier lack visit records. Their final result
    counts can be displayed but cannot establish sweep membership. In that
    case ``all_cases_completed`` is unknown (``None``) unless the run is known
    to be incomplete. Unavailable counts are ``None`` and no failed IDs are
    inferred from retained cases.
    """
    if isinstance(manifest_or_path, (str, Path)):
        with open(manifest_or_path) as f:
            manifest = json.load(f)
    else:
        manifest = dict(manifest_or_path)
        manifest["cases"] = dict(manifest_or_path.get("cases", {}))
    _refresh_manifest_summary(manifest)
    return dict(manifest["summary"])


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "schema_version": BATCH_MANIFEST_SCHEMA,
            "created_at": _utc_now(),
            "updated_at": None,
            "sweep": {},
            "cases": {},
            "summary": {},
        }
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("schema_version") != BATCH_MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported batch manifest schema: {manifest.get('schema_version')!r}"
        )
    manifest.setdefault("cases", {})
    return manifest


def _write_manifest_atomic(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _refresh_manifest_summary(manifest)
    manifest["updated_at"] = _utc_now()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, default=_jsonable)
        f.write("\n")
    tmp.replace(path)


def _artifact_path(root: Path, artifact_path: str) -> Path | None:
    if not isinstance(artifact_path, str) or not artifact_path:
        return None
    path = Path(artifact_path)
    if str(path) == ".":
        return None
    candidate = path if path.is_absolute() else root / path
    if _path_relative_to(candidate, root) is None:
        return None
    return candidate


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _artifact_metadata(root: Path, artifacts: dict[str, str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for name, artifact_path in artifacts.items():
        candidate = _artifact_path(root, artifact_path)
        if candidate is None or not candidate.is_file():
            raise ValueError(
                "artifact paths must point to files inside the output directory"
            )
        stat = candidate.stat()
        metadata[str(name)] = {
            "path": artifact_path,
            "size": stat.st_size,
            "sha256": _hash_file(candidate),
        }
    return metadata


def _artifact_metadata_valid(
    root: Path,
    artifacts: dict[str, str],
    artifact_metadata: Any,
) -> bool:
    if not isinstance(artifact_metadata, dict):
        return False
    try:
        current = _artifact_metadata(root, artifacts)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return False
    return current == artifact_metadata


def _completed_record_valid(
    root: Path,
    record: dict[str, Any],
    expected_run_fingerprint: str,
    expected_params: dict[str, Any],
    expected_params_digest: str,
) -> bool:
    metrics = record.get("metrics")
    artifacts = record.get("artifacts")
    return (
        record.get("status") == "completed"
        and record.get("run_fingerprint") == expected_run_fingerprint
        and record.get("params") == expected_params
        and record.get("params_digest") == expected_params_digest
        and isinstance(metrics, dict)
        and len(metrics) > 0
        and isinstance(artifacts, dict)
        and _artifact_metadata_valid(root, artifacts, record.get("artifact_metadata"))
    )


def _path_relative_to(path: Path, root: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def _normalize_artifacts(
    output_root: Path,
    case_dir: Path,
    artifacts: dict[str, Any],
) -> dict[str, str]:
    """Normalize artifact paths to manifest-stable strings.

    ``artifact_fn`` is usually called with ``case_dir`` and naturally returns
    case-local paths such as ``"metrics.json"``.  The manifest, however, needs
    paths that can be validated from the output root during a later resume.
    An existing case-relative file takes precedence over an output-root
    namesake. If no case-relative candidate exists, an output-root-relative
    path is preserved; use an absolute in-root path to select a root namesake.
    Absolute paths inside ``output_root`` are stored relatively. Paths outside the
    output root and ``..`` escapes are rejected so manifests remain portable.
    """
    normalized: dict[str, str] = {}
    for name, value in artifacts.items():
        if isinstance(value, Path):
            artifact_path = value
        elif isinstance(value, str):
            artifact_path = Path(value)
        else:
            raise ValueError("artifact_fn must return path strings or Path values")

        if str(artifact_path) in ("", "."):
            raise ValueError("artifact paths must not be empty or '.'")

        if artifact_path.is_absolute():
            rel = _path_relative_to(artifact_path, output_root)
            if rel is None:
                raise ValueError("artifact paths must stay inside output_dir")
            normalized[str(name)] = rel
            continue

        root_candidate = output_root / artifact_path
        case_candidate = case_dir / artifact_path
        if (
            _path_relative_to(root_candidate, output_root) is None
            and _path_relative_to(case_candidate, output_root) is None
        ):
            raise ValueError("artifact paths must stay inside output_dir")
        if case_candidate.is_file():
            normalized[str(name)] = case_candidate.relative_to(output_root).as_posix()
        elif root_candidate.exists():
            normalized[str(name)] = artifact_path.as_posix()
        else:
            normalized[str(name)] = artifact_path.as_posix()
    return normalized


def run_batch_with_manifest(
    sim_factory: Callable[..., Any],
    sweep: ParameterSweep,
    output_dir: str | Path,
    *,
    run_kwargs: dict | None = None,
    metric_fn: Callable[[Any], dict[str, Any]] | None = None,
    artifact_fn: Callable[
        [Path, dict[str, Any], Any], dict[str, str | Path] | None
    ] | None = None,
    resume: bool = True,
    continue_on_error: bool = False,
    manifest_name: str = "manifest.json",
    run_fingerprint: str | None = None,
    include_environment: bool = True,
) -> list[BatchCaseResult]:
    """Run a sequential sweep with durable per-case provenance.

    The runner records stable case ids, parameters, status, timings, metrics,
    and optional artifact paths.  ``artifact_fn`` may return paths relative to
    the case directory, paths relative to the output root, or absolute paths
    inside the output root. An existing case-relative file wins when the same
    relative path also exists at the output root; an absolute path selects
    either file explicitly. To rebuild provenance from an older manifest that
    selected a root namesake, run once with ``resume=False``.
    The runner automatically fingerprints ``run_kwargs`` so changing run
    settings (for example ``n_steps``) invalidates resume.  Pass
    ``run_fingerprint`` when simulation factory, metric semantics, or external
    inputs changed but ``run_kwargs`` did not. After upgrading rfx, use a new
    ``run_fingerprint`` or ``resume=False`` to recompute the selected cases.
    A version change alone warns on reuse and keeps the saved result.
    Each case records its producing ``rfx_version`` even if ``include_environment``
    is false. Older cases without this information have an unknown version.
    The optional top-level environment describes only the latest invocation.

    When ``resume=True``, a case is
    skipped only if the manifest record is completed, has the expected run
    fingerprint, contains at least one metric, and all declared artifact paths
    still exist. A timeout while validating saved artifacts propagates before
    the case starts. With ``continue_on_error=True``, failures during case
    execution are recorded and later cases continue. The default is fail-fast.
    """
    if run_kwargs is None:
        run_kwargs = {}
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / manifest_name
    manifest = _read_manifest(manifest_path)
    manifest["sweep"] = {"keys": sweep.keys, "total": sweep.total}
    run_kwargs_json = _jsonable(run_kwargs, run_setting=True)
    expected_run_fingerprint = _run_fingerprint(run_kwargs_json, run_fingerprint)
    manifest["run_config"] = {
        "run_kwargs": run_kwargs_json,
        "user_fingerprint": run_fingerprint,
        "run_fingerprint": expected_run_fingerprint,
    }
    from rfx import __version__ as rfx_version

    if include_environment:
        manifest["environment"] = _environment_metadata(rfx_version)
    else:
        manifest.pop("environment", None)
    for saved in manifest["cases"].values():
        if isinstance(saved, dict):
            saved.setdefault("rfx_version", None)
    warned_versions = set()
    visits: list[dict[str, str]] = []
    manifest["last_run"] = {
        "started_at": _utc_now(),
        "completed_at": None,
        "status": "running",
        "resume": bool(resume),
        "run_fingerprint": expected_run_fingerprint,
        "result_status_counts": {},
        "visits": visits,
    }

    returned: list[BatchCaseResult] = []
    for params in sweep.combinations():
        params_json = _jsonable(params)
        case_id = case_id_from_params(params_json)
        params_digest = _json_digest(params_json)
        case_dir = output_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        existing = manifest["cases"].get(case_id)
        visit = {"case_id": case_id, "status": "running"}
        visits.append(visit)
        if (
            resume
            and isinstance(existing, dict)
            and _completed_record_valid(
                output_root,
                existing,
                expected_run_fingerprint,
                params_json,
                params_digest,
            )
        ):
            source = existing["rfx_version"]
            if not isinstance(source, str) or not source:
                source = "unknown"
            if source != rfx_version and source not in warned_versions:
                warnings.warn(
                    f"Reusing saved batch results from rfx version {source} "
                    f"with current rfx {rfx_version}. Use a new run_fingerprint "
                    "or resume=False to recompute the selected cases.",
                    ConfigurationWarning, stacklevel=2,
                )
                warned_versions.add(source)
            visit["status"] = "skipped"
            _write_manifest_atomic(manifest_path, manifest)
            returned.append(BatchCaseResult(
                case_id=case_id,
                params=existing.get("params", params_json),
                status="skipped",
                metrics=existing.get("metrics", {}),
                artifacts=existing.get("artifacts", {}),
                result=None,
                skipped=True,
            ))
            continue

        start = time.time()
        record = {
            "case_id": case_id,
            "params": params_json,
            "params_digest": params_digest,
            "rfx_version": rfx_version,
            "run_fingerprint": expected_run_fingerprint,
            "run_config": manifest["run_config"],
            "status": "running",
            "started_at": _utc_now(),
            "completed_at": None,
            "duration_s": None,
            "metrics": {},
            "artifacts": {},
            "error": None,
        }
        manifest["cases"][case_id] = record
        _write_manifest_atomic(manifest_path, manifest)

        try:
            sim = sim_factory(**params)
            result = sim.run(**run_kwargs)
            metrics = _jsonable(
                metric_fn(result) if metric_fn else {"completed": True}
            )
            if not isinstance(metrics, dict):
                raise ValueError("metric_fn must return a dict")
            artifacts = (
                artifact_fn(case_dir, params_json, result) if artifact_fn else {}
            )
            artifacts = _jsonable(artifacts or {})
            if not isinstance(artifacts, dict):
                raise ValueError("artifact_fn must return a dict of artifact paths")
            artifacts = _normalize_artifacts(output_root, case_dir, artifacts)
            artifact_metadata = _artifact_metadata(output_root, artifacts)

            record.update({
                "status": "completed",
                "completed_at": _utc_now(),
                "duration_s": time.time() - start,
                "metrics": metrics,
                "artifacts": artifacts,
                "artifact_metadata": artifact_metadata,
                "error": None,
            })
            visit["status"] = "completed"
            _write_manifest_atomic(manifest_path, manifest)
            returned.append(BatchCaseResult(
                case_id=case_id,
                params=params_json,
                status="completed",
                metrics=metrics,
                artifacts=artifacts,
                result=result,
            ))
        except Exception as exc:
            record.update({
                "status": "failed",
                "completed_at": _utc_now(),
                "duration_s": time.time() - start,
                "error": f"{type(exc).__name__}: {exc}",
            })
            visit["status"] = "failed"
            returned.append(BatchCaseResult(
                case_id=case_id,
                params=params_json,
                status="failed",
                metrics={},
                artifacts={},
                result=None,
                error=record["error"],
            ))
            if not continue_on_error:
                manifest["last_run"].update({
                    "completed_at": _utc_now(),
                    "status": "failed",
                    "result_status_counts": _status_counts_from_results(returned),
                })
            _write_manifest_atomic(manifest_path, manifest)
            if not continue_on_error:
                raise

    manifest["last_run"].update({
        "completed_at": _utc_now(),
        "status": "completed",
        "result_status_counts": _status_counts_from_results(returned),
    })
    _write_manifest_atomic(manifest_path, manifest)
    return returned


class SimulationDataset:
    """Structured dataset from batch simulation results.

    Parameters
    ----------
    inputs : ndarray, shape (n_samples, n_params)
    outputs : ndarray, shape (n_samples, n_outputs)
    input_keys : list of str
    """

    def __init__(self, inputs: np.ndarray, outputs: np.ndarray,
                 input_keys: list[str]):
        self.inputs = inputs
        self.outputs = outputs
        self.input_keys = input_keys

    @classmethod
    def from_results(
        cls,
        results: list[tuple[dict, Any]],
        input_keys: list[str],
        output_fn: Callable,
    ) -> "SimulationDataset":
        """Build dataset from a list of (params, result) pairs.

        For example, use ``[(p, factory(**p).run(**kw)) for p in
        sweep.combinations()]`` or ``[(c.params, c.result) for c in
        run_batch_with_manifest(...)]``.

        Parameters
        ----------
        results : list of (params_dict, Result)
        input_keys : which param keys to use as inputs
        output_fn : callable(Result) -> 1D array of output values
            Each vector is copied before the next call, so the callback may
            reuse its output buffer.
        """
        X_rows, Y_rows = [], []
        for params, result in results:
            X_rows.append([params[k] for k in input_keys])
            Y_rows.append(np.asarray(output_fn(result)).flatten())
        return cls(
            inputs=np.array(X_rows),
            outputs=np.array(Y_rows),
            input_keys=input_keys,
        )

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X, Y) arrays."""
        return self.inputs, self.outputs

    def to_hdf5(self, path: str):
        """Save to HDF5 file."""
        from rfx.io import _hdf5_output

        with _hdf5_output(path) as f:
            f.create_dataset("inputs", data=self.inputs)
            f.create_dataset("outputs", data=self.outputs)
            f.attrs["input_keys"] = self.input_keys

    def to_csv(self, path: str):
        """Save to CSV file."""
        from rfx.io import _staged_output

        header = ",".join(self.input_keys +
                          [f"y{i}" for i in range(self.outputs.shape[1])])
        data = np.hstack([self.inputs, self.outputs])
        with _staged_output(path) as staged:
            np.savetxt(staged, data, delimiter=",", header=header, comments="")
