"""Manifest-backed batch provenance and resume tests."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx.batch import (
    BATCH_MANIFEST_SCHEMA,
    ParameterSweep,
    case_id_from_params,
    run_batch_with_manifest,
    summarize_batch_manifest,
)


class _FakeSimulation:
    def __init__(self, value: float, calls: list[float]):
        self.value = value
        self.calls = calls

    def run(self, **kwargs):
        self.calls.append(self.value)
        return type("R", (), {"value": self.value, "kwargs": kwargs})()


def _write_metric_artifact(case_dir: Path, params, result):
    """A case-relative artifact path lets resume validation work across processes."""
    path = case_dir / "metrics.json"
    path.write_text(json.dumps({"value": float(result.value)}))
    return {"metrics": "metrics.json"}


def test_case_id_from_params_is_stable_across_dict_order():
    assert case_id_from_params({"b": 2.0, "a": 1.0}) == case_id_from_params({"a": 1.0, "b": 2.0})


def test_parameter_sweep_preserves_typed_values():
    sweep = ParameterSweep(material=["air", "pec"], enabled=[True, False], n=[3])

    combos = list(sweep.combinations())

    assert combos == [
        {"material": "air", "enabled": True, "n": 3},
        {"material": "air", "enabled": False, "n": 3},
        {"material": "pec", "enabled": True, "n": 3},
        {"material": "pec", "enabled": False, "n": 3},
    ]
    assert all(isinstance(c["material"], str) for c in combos)
    assert all(isinstance(c["enabled"], bool) for c in combos)
    assert all(isinstance(c["n"], int) for c in combos)


def test_run_batch_with_manifest_records_and_resumes_completed_cases(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0, 2.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 3},
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    assert [r.status for r in first] == ["completed", "completed"]
    assert calls == [1.0, 2.0]

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["schema_version"] == BATCH_MANIFEST_SCHEMA
    assert manifest["sweep"] == {"keys": ["width"], "total": 2}
    assert manifest["summary"]["all_cases_completed"] is True
    assert manifest["summary"]["status_counts"] == {"completed": 2}
    assert "environment" in manifest
    assert manifest["environment"]["python_version"]
    assert manifest["last_run"]["status"] == "completed"
    assert manifest["last_run"]["result_status_counts"] == {"completed": 2}
    assert len(manifest["cases"]) == 2
    assert all(record["status"] == "completed" for record in manifest["cases"].values())

    def forbidden_factory(width):  # pragma: no cover
        raise AssertionError("resume should skip completed cases")

    second = run_batch_with_manifest(
        forbidden_factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 3},
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )
    assert [r.status for r in second] == ["skipped", "skipped"]
    assert all(r.skipped for r in second)
    assert [r.metrics["value"] for r in second] == [1.0, 2.0]
    assert all(r.artifacts["metrics"].startswith(r.case_id + "/") for r in first)
    assert all(
        "sha256" in record["artifact_metadata"]["metrics"]
        for record in manifest["cases"].values()
    )
    manifest_after_resume = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest_after_resume["last_run"]["status"] == "completed"
    assert manifest_after_resume["last_run"]["result_status_counts"] == {"skipped": 2}
    assert summarize_batch_manifest(tmp_path / "manifest.json")["all_cases_completed"] is True


@pytest.mark.parametrize("continue_on_error", [False, True])
def test_resume_preserves_completed_case_on_artifact_timeout(tmp_path, monkeypatch, continue_on_error):
    from rfx import batch

    calls = []

    def factory(width):
        calls.append(width)
        return _FakeSimulation(width, [])

    def run():
        return run_batch_with_manifest(
            factory, ParameterSweep(width=[1.0]), tmp_path,
            artifact_fn=_write_metric_artifact,
            continue_on_error=continue_on_error, include_environment=False,
        )

    first, = run()
    manifest = tmp_path / "manifest.json"
    artifact = tmp_path / first.artifacts["metrics"]
    saved_manifest = manifest.read_bytes()
    saved_artifact = artifact.read_bytes()
    timeout = TimeoutError("artifact read")
    hash_file = batch._hash_file
    reads = []

    def interrupted(path):
        reads.append(path)
        if len(reads) == 1:
            raise timeout
        return hash_file(path)

    monkeypatch.setattr(batch, "_hash_file", interrupted)
    with pytest.raises(TimeoutError) as caught:
        run()
    assert caught.value is timeout
    assert reads == [artifact]
    assert manifest.read_bytes() == saved_manifest
    assert artifact.read_bytes() == saved_artifact
    assert run()[0].status == "skipped"
    assert calls == [1.0]


def test_resume_does_not_skip_completed_record_with_missing_artifact(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    assert first[0].status == "completed"
    artifact = tmp_path / first[0].artifacts["metrics"]
    artifact.unlink()

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )
    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]
    assert artifact.exists()


def test_resume_does_not_skip_when_manifest_params_are_corrupt(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"][first[0].case_id]["params"] = {"width": 999.0}
    manifest_path.write_text(json.dumps(manifest))

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )

    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]


def test_resume_does_not_skip_when_artifact_content_changes(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    artifact = tmp_path / first[0].artifacts["metrics"]
    artifact.write_text(json.dumps({"value": 999.0}))

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )

    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]


def test_resume_does_not_skip_completed_record_with_empty_artifact_path(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    assert first[0].status == "completed"

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"][first[0].case_id]["artifacts"] = {"bad": ""}
    manifest_path.write_text(json.dumps(manifest))

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )
    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]


def test_resume_does_not_skip_completed_record_with_empty_metrics(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    assert first[0].status == "completed"

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"][first[0].case_id]["metrics"] = {}
    manifest_path.write_text(json.dumps(manifest))

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )
    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]


def test_artifact_fn_empty_path_marks_case_failed(tmp_path: Path):
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, [])

    def bad_artifact(case_dir: Path, params, result):
        return {"bad": ""}

    with pytest.raises(ValueError, match="artifact paths"):
        run_batch_with_manifest(
            factory,
            sweep,
            tmp_path,
            metric_fn=lambda r: {"value": float(r.value)},
            artifact_fn=bad_artifact,
        )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    record = next(iter(manifest["cases"].values()))
    assert record["status"] == "failed"
    assert "ValueError" in record["error"]


def test_run_kwargs_change_invalidates_resume(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 3},
        metric_fn=lambda r: {"value": float(r.value), "n_steps": r.kwargs["n_steps"]},
        artifact_fn=_write_metric_artifact,
    )
    assert first[0].status == "completed"

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 4},
        metric_fn=lambda r: {"value": float(r.value), "n_steps": r.kwargs["n_steps"]},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )
    assert second[0].status == "completed"
    assert second[0].metrics["n_steps"] == 4
    assert calls == [1.0, 1.0]


@pytest.mark.parametrize("single_bin", [False, True], ids=["elided", "rounded"])
def test_resume_tracks_jax_frequency_values(tmp_path: Path, single_bin):
    import jax.numpy as jnp

    calls: list[float] = []
    if single_bin:
        grid = jnp.array([15_600_000_000.0], dtype=jnp.float32)
        before, after = 15_600_000_000.0, 16_400_000_000.0
    else:
        grid = jnp.arange(1, 1002, dtype=jnp.float32)
        before, after = 501.0, 501.5
    middle = len(grid) // 2
    changed = grid.at[middle].set(after)

    def run(grid):
        case, = run_batch_with_manifest(
            lambda width: _FakeSimulation(width, calls),
            ParameterSweep(width=[1.0]),
            tmp_path,
            run_kwargs={"s_param_freqs": grid},
            metric_fn=lambda r: {"Hz": float(r.kwargs["s_param_freqs"][middle])},
        )
        return case

    with np.printoptions(precision=1 if single_bin else 8, threshold=1000):
        assert run(grid).metrics == {"Hz": before}
        rerun = run(changed)
    assert rerun.status == "completed"
    assert rerun.metrics == {"Hz": after}
    with np.printoptions(precision=8, threshold=2000):
        resumed = run(changed.copy())
    assert resumed.status == "skipped"
    assert resumed.metrics == {"Hz": after}
    assert calls == [1.0, 1.0]


def test_user_run_fingerprint_change_invalidates_resume(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 3},
        run_fingerprint="mesh-a",
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )
    first_manifest = json.loads((tmp_path / "manifest.json").read_text())
    first_fp = first_manifest["cases"][first[0].case_id]["run_fingerprint"]

    second = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 3},
        run_fingerprint="mesh-b",
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        resume=True,
    )
    second_manifest = json.loads((tmp_path / "manifest.json").read_text())
    record = second_manifest["cases"][second[0].case_id]

    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]
    assert record["run_config"]["user_fingerprint"] == "mesh-b"
    assert record["run_fingerprint"] != first_fp


def test_failed_manifest_record_is_not_resumed_as_completed(tmp_path: Path):
    calls: list[str] = []
    sweep = ParameterSweep(width=[1.0])

    class _FailingSimulation:
        def run(self, **kwargs):
            calls.append("failed")
            raise RuntimeError("intentional boom")

    def failing_factory(width):
        return _FailingSimulation()

    with pytest.raises(RuntimeError, match="intentional boom"):
        run_batch_with_manifest(
            failing_factory,
            sweep,
            tmp_path,
            run_kwargs={"n_steps": 3},
            run_fingerprint="failure-case",
        )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    record = next(iter(manifest["cases"].values()))
    assert record["status"] == "failed"
    assert "RuntimeError" in record["error"]
    assert record["params"] == {"width": 1.0}
    assert record["params_digest"]
    assert record["run_fingerprint"]
    assert record["run_config"]["run_kwargs"] == {"n_steps": 3}
    assert record["run_config"]["user_fingerprint"] == "failure-case"
    assert record["started_at"]
    assert record["completed_at"]
    assert record["duration_s"] >= 0.0

    def factory(width):
        return _FakeSimulation(width, [])

    second = run_batch_with_manifest(factory, sweep, tmp_path, resume=True)
    assert second[0].status == "completed"
    assert calls == ["failed"]


def test_continue_on_error_records_failure_and_runs_remaining_cases(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0, 2.0, 3.0])

    class _MaybeFailingSimulation:
        def __init__(self, width: float):
            self.width = width

        def run(self, **kwargs):
            calls.append(self.width)
            if self.width == 2.0:
                raise RuntimeError("boom")
            return type("R", (), {"value": self.width})()

    def factory(width):
        return _MaybeFailingSimulation(width)

    results = run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
        continue_on_error=True,
    )

    assert calls == [1.0, 2.0, 3.0]
    assert [r.status for r in results] == ["completed", "failed", "completed"]
    assert "RuntimeError" in results[1].error

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert sum(
        1 for record in manifest["cases"].values()
        if record["status"] == "failed"
    ) == 1


@pytest.mark.parametrize("steps, resume", [(2, True), (2, False), (1, False)])
def test_summary_counts_only_current_visits(tmp_path, steps, resume):
    path = tmp_path / "manifest.json"
    calls = []
    widths = [1, 2, 3]
    run_batch_with_manifest(
        lambda width: _FakeSimulation(width, calls), ParameterSweep(width=widths),
        tmp_path, run_kwargs={"n_steps": 1}, include_environment=False,
    )
    dispatches = []
    handoffs = []

    def factory(width):
        dispatches.append(summarize_batch_manifest(path))
        return _FakeSimulation(width, calls)

    class Watch(ParameterSweep):
        def combinations(self):
            for params in super().combinations():
                yield params
                handoffs.append(json.loads(path.read_text())["summary"])

    run_batch_with_manifest(
        factory, Watch(width=widths), tmp_path, run_kwargs={"n_steps": steps},
        resume=resume, include_environment=False,
    )
    assert [s["completed_case_count"] for s in dispatches] == [0, 1, 2]
    assert [s["running_case_count"] for s in dispatches] == [1, 1, 1]
    assert [s["completed_case_count"] for s in handoffs] == [1, 2, 3]
    assert all(s["last_run_status"] == "running" for s in handoffs)
    assert not any(s["all_cases_completed"] for s in handoffs)
    assert summarize_batch_manifest(path)["all_cases_completed"] is True


def test_narrowed_resume_preserves_excluded_cases(tmp_path):
    path = tmp_path / "manifest.json"
    calls = []
    progress = []

    class Watch(ParameterSweep):
        def combinations(self):
            for params in super().combinations():
                yield params
                progress.append(summarize_batch_manifest(path)["completed_case_count"])

    def run(widths):
        return run_batch_with_manifest(
            lambda width: _FakeSimulation(width, calls), Watch(width=widths),
            tmp_path, include_environment=False,
        )

    run([1, 2, 3, 4])
    progress.clear()
    run([4, 2])
    assert progress == [1, 2]
    manifest = json.loads(path.read_text())
    summary = summarize_batch_manifest(manifest)
    assert summary["case_count"] == summary["expected_total"] == 2
    assert summary["status_counts"] == {"completed": 2}
    assert summary["stored_status_counts"] == {"completed": 4}
    assert summary["all_cases_completed"] is True
    assert manifest["last_run"]["result_status_counts"] == {"skipped": 2}
    del manifest["last_run"]["visits"]
    legacy = summarize_batch_manifest(manifest)
    assert legacy["completed_case_count"] == 2
    assert legacy["all_cases_completed"] is None
    assert [row.status for row in run([1, 2, 3, 4])] == ["skipped"] * 4
    assert calls == [1, 2, 3, 4]


def test_summary_preserves_failed_visit_when_same_case_succeeds(tmp_path):
    path = tmp_path / "manifest.json"
    attempts = []

    def factory(width):
        attempts.append(summarize_batch_manifest(path))
        if len(attempts) == 1:
            raise ValueError("first attempt")
        return _FakeSimulation(width, [])

    run_batch_with_manifest(
        factory, ParameterSweep(width=[1, 1]), tmp_path,
        continue_on_error=True, include_environment=False,
    )
    assert attempts[1]["last_run_status"] == "running"
    summary = summarize_batch_manifest(path)
    assert summary["status_counts"] == {"completed": 1, "failed": 1}
    assert summary["failed_case_ids"] == [case_id_from_params({"width": 1})]
    assert summary["stored_case_count"] == 1
    assert summary["all_cases_completed"] is False


def test_legacy_summary_cannot_infer_completion_from_matching_totals():
    manifest = {
        "sweep": {"total": 2},
        "run_config": {"run_fingerprint": "current"},
        "cases": {
            "a": {"status": "completed", "run_fingerprint": "current"},
            "b": {"status": "completed", "run_fingerprint": "earlier"},
        },
    }
    summary = summarize_batch_manifest(manifest)
    assert summary["stored_case_count"] == 2
    assert summary["completed_case_count"] is None
    assert summary["all_cases_completed"] is None


def test_legacy_summary_does_not_attribute_stored_cases_to_current_run():
    manifest = {
        "sweep": {"total": 2},
        "cases": {"old": {"status": "failed"}, "current": {"status": "running"}},
        "last_run": {"status": "running", "result_status_counts": {}},
    }
    summary = summarize_batch_manifest(manifest)
    assert summary["running_case_count"] is None
    assert summary["completed_case_count"] is None
    assert summary["stored_status_counts"] == {"failed": 1, "running": 1}
    assert summary["all_cases_completed"] is False

    manifest["cases"] = {"old": {"status": "failed"}, "current": {"status": "completed"}}
    manifest["last_run"] = {
        "status": "completed", "result_status_counts": {"failed": 1, "completed": 1},
    }
    summary = summarize_batch_manifest(manifest)
    assert summary["failed_case_count"] == 1
    assert summary["failed_case_ids"] == []


def test_summarize_batch_manifest_accepts_dict_or_path(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    run_batch_with_manifest(
        factory,
        sweep,
        tmp_path,
        metric_fn=lambda r: {"value": float(r.value)},
        artifact_fn=_write_metric_artifact,
    )

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert summarize_batch_manifest(manifest_path) == summarize_batch_manifest(manifest)
    assert summarize_batch_manifest(manifest)["status_counts"] == {"completed": 1}


def test_manifest_without_metric_fn_still_records_resume_metric(tmp_path: Path):
    calls: list[float] = []
    sweep = ParameterSweep(width=[1.0])

    def factory(width):
        return _FakeSimulation(width, calls)

    first = run_batch_with_manifest(factory, sweep, tmp_path)
    assert first[0].metrics == {"completed": True}

    def forbidden_factory(width):  # pragma: no cover
        raise AssertionError("default completion metric should permit resume")

    second = run_batch_with_manifest(forbidden_factory, sweep, tmp_path, resume=True)
    assert second[0].status == "skipped"
    assert second[0].metrics == {"completed": True}
    assert calls == [1.0]


def _physical_factory(amplitude: float):
    sim = Simulation(freq_max=5e9, domain=(0.02, 0.02, 0.02), boundary="pec", dx=0.002)
    sim.add_port(
        (0.005, 0.01, 0.01),
        "ez",
        waveform=GaussianPulse(f0=3e9, amplitude=amplitude),
    )
    return sim


def _physical_metric(result):
    ts = np.asarray(result.time_series)
    samples = int(ts.shape[0]) if ts.ndim >= 1 else 0
    ts_peak = float(np.max(np.abs(ts))) if ts.size else 0.0
    state = result.state
    field_peak = max(
        float(np.max(np.abs(np.asarray(getattr(state, comp)))))
        for comp in ("ex", "ey", "ez", "hx", "hy", "hz")
    )
    return {
        "peak_time_series": ts_peak,
        "peak_field": field_peak,
        "samples": samples,
    }


def _physical_artifact(case_dir: Path, params, result):
    path = case_dir / "physical_metric.json"
    path.write_text(json.dumps(_physical_metric(result), sort_keys=True))
    return {"physical_metric": "physical_metric.json"}


def test_tiny_physical_sweep_records_metrics_and_resumes(tmp_path: Path):
    """Physical gate: tiny FDTD sweep metrics persist and resume skips cases."""
    sweep = ParameterSweep(amplitude=[1.0, 2.0])
    first = run_batch_with_manifest(
        _physical_factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 20},
        metric_fn=_physical_metric,
        artifact_fn=_physical_artifact,
    )

    assert [r.status for r in first] == ["completed", "completed"]
    assert all(r.metrics["samples"] == 20 for r in first)
    assert all(r.metrics["peak_field"] >= 0.0 for r in first)
    assert first[1].metrics["peak_field"] > first[0].metrics["peak_field"]
    assert first[1].metrics["peak_time_series"] >= first[0].metrics["peak_time_series"]
    manifest_before = json.loads((tmp_path / "manifest.json").read_text())

    def forbidden_factory(amplitude):  # pragma: no cover
        raise AssertionError("resume should skip completed physical cases")

    second = run_batch_with_manifest(
        forbidden_factory,
        sweep,
        tmp_path,
        run_kwargs={"n_steps": 20},
        metric_fn=_physical_metric,
        artifact_fn=_physical_artifact,
        resume=True,
    )
    assert [r.status for r in second] == ["skipped", "skipped"]
    assert [r.metrics for r in second] == [r.metrics for r in first]
    manifest_after = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest_after["cases"] == manifest_before["cases"]


def test_case_artifact_collision_tracks_case_and_reruns_on_tampering(tmp_path: Path):
    """A root namesake cannot replace a callback's case-local artifact."""
    root_bytes = b"root artifact: 0\n"
    case_bytes = b"case artifact: 1\n"
    (tmp_path / "metrics.json").write_bytes(root_bytes)
    calls = []

    def factory(width):
        return _FakeSimulation(width, calls)

    def artifact(case_dir, params, result):
        (case_dir / "metrics.json").write_bytes(case_bytes)
        return {"metrics": "metrics.json"}

    sweep = ParameterSweep(width=[1.0])
    first = run_batch_with_manifest(factory, sweep, tmp_path, artifact_fn=artifact)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    metadata = manifest["cases"][first[0].case_id]["artifact_metadata"]["metrics"]
    unchanged = run_batch_with_manifest(factory, sweep, tmp_path, artifact_fn=artifact)
    (tmp_path / first[0].case_id / "metrics.json").write_bytes(b"case tampered: 9\n")
    second = run_batch_with_manifest(factory, sweep, tmp_path, artifact_fn=artifact)
    print(json.dumps({
        "recorded_path": first[0].artifacts["metrics"],
        "recorded_sha256": metadata["sha256"],
        "expected_case_sha256": hashlib.sha256(case_bytes).hexdigest(),
        "unchanged_status": unchanged[0].status,
        "case_tamper_status": second[0].status,
        "run_count": len(calls),
    }, sort_keys=True), file=sys.stderr)

    assert first[0].artifacts == {"metrics": f"{first[0].case_id}/metrics.json"}
    assert metadata == {
        "path": f"{first[0].case_id}/metrics.json",
        "size": len(case_bytes),
        "sha256": hashlib.sha256(case_bytes).hexdigest(),
    }
    assert unchanged[0].status == "skipped"
    assert second[0].status == "completed"
    assert calls == [1.0, 1.0]
    assert (tmp_path / "metrics.json").read_bytes() == root_bytes


@pytest.mark.parametrize("style", [
    "case-relative", "root-relative", "absolute", "root-only", "absolute-root-collision",
    "root-file-case-directory",
])
def test_artifact_path_forms_preserve_selected_file(tmp_path: Path, style):
    """Unambiguous supported paths retain their file identity and resume hashes."""
    calls = []
    contents = b"selected artifact\n"

    def factory(width):
        return _FakeSimulation(width, calls)

    def artifact(case_dir, params, result):
        root_selected = style in ("root-only", "absolute-root-collision", "root-file-case-directory")
        path = (tmp_path if root_selected else case_dir) / "metrics.json"
        path.write_bytes(contents)
        if style == "absolute-root-collision":
            (case_dir / "metrics.json").write_bytes(b"unselected case artifact\n")
        elif style == "root-file-case-directory":
            (case_dir / "metrics.json").mkdir(exist_ok=True)
        if style in ("absolute", "absolute-root-collision"):
            value = path.resolve()
        elif style == "root-relative":
            value = path.relative_to(tmp_path)
        else:
            value = "metrics.json"
        return {"metrics": value}

    sweep = ParameterSweep(width=[1.0])
    first = run_batch_with_manifest(factory, sweep, tmp_path, artifact_fn=artifact)
    expected_path = (
        "metrics.json" if style in ("root-only", "absolute-root-collision", "root-file-case-directory")
        else f"{first[0].case_id}/metrics.json"
    )
    assert first[0].artifacts == {"metrics": expected_path}
    second = run_batch_with_manifest(factory, sweep, tmp_path, artifact_fn=artifact)
    assert second[0].status == "skipped"
    (tmp_path / expected_path).write_bytes(b"changed artifact\n")
    third = run_batch_with_manifest(factory, sweep, tmp_path, artifact_fn=artifact)
    assert third[0].status == "completed"
    assert calls == [1.0, 1.0]


@pytest.mark.parametrize("include_environment", [True, False])
def test_resume_keeps_case_versions_across_upgrades(tmp_path, monkeypatch, include_environment):
    import warnings

    import rfx
    from rfx.errors import ConfigurationWarning

    calls = []

    def run(widths, **options):
        return run_batch_with_manifest(
            lambda width: _FakeSimulation(width, calls), ParameterSweep(width=widths), tmp_path,
            metric_fn=lambda result: {"width": result.value}, artifact_fn=_write_metric_artifact,
            include_environment=include_environment, **options,
        )

    monkeypatch.setattr(rfx, "__version__", "2.3.1")
    first = run([1, 2])
    files = [tmp_path / case.artifacts["metrics"] for case in first]
    original = [f.read_bytes() for f in files]
    monkeypatch.setattr(rfx, "__version__", "2.3.2")
    with pytest.warns(ConfigurationWarning, match=r"2\.3\.1.*2\.3\.2.*run_fingerprint") as caught:
        rows = run([1, 2, 3])
    assert len(caught) == 1
    assert [r.status for r in rows] == ["skipped", "skipped", "completed"]
    assert [r.metrics["width"] for r in rows] == [1, 2, 3]
    assert [f.read_bytes() for f in files] == original
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    if include_environment:
        assert manifest["environment"]["rfx_version"] == "2.3.2"
    else:
        assert "environment" not in manifest
    assert [manifest["cases"][r.case_id]["rfx_version"] for r in rows] == ["2.3.1", "2.3.1", "2.3.2"]
    with pytest.warns(ConfigurationWarning, match="2.3.1"):
        run([2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConfigurationWarning)
        assert run([3])[0].skipped
        assert not run([2], run_fingerprint="fresh")[0].skipped
        assert not run([1], resume=False)[0].skipped
    assert calls == [1, 2, 3, 2, 1]
    refreshed = json.loads((tmp_path / "manifest.json").read_text())
    assert {v["rfx_version"] for v in refreshed["cases"].values()} == {"2.3.2"}


def test_resume_never_infers_legacy_case_version_from_last_environment(tmp_path):
    from rfx.errors import ConfigurationWarning

    path = tmp_path / "manifest.json"
    args = (lambda width: _FakeSimulation(width, []), ParameterSweep(width=[1]), tmp_path)
    row, = run_batch_with_manifest(*args)
    old = json.loads(path.read_text())
    old["cases"][row.case_id].pop("rfx_version", None)
    old["environment"]["rfx_version"] = "2.3.1"
    path.write_text(json.dumps(old))
    with pytest.warns(ConfigurationWarning, match="unknown.*resume=False"):
        skipped, = run_batch_with_manifest(*args, include_environment=False)
    assert skipped.skipped
    saved = json.loads(path.read_text())
    assert saved["cases"][row.case_id]["rfx_version"] is None
    assert "environment" not in saved
