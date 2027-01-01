"""JSON report contents and destination preservation on export failures."""

import json

import numpy as np
import pytest

from rfx import Grid, Result, Simulation, export_geometry_json, save_experiment_report


@pytest.mark.parametrize("samples, peak", [
    (np.empty((3, 0)), None),
    (np.zeros((3, 1)), 0.0),
    (np.array([[1.0], [-2.5], [0.0]]), 2.5),
], ids=["no-probes", "measured-zero", "negative-extreme"])
def test_experiment_report_preserves_grid_and_probe_summary(tmp_path, samples, peak):
    domain = (0.010, 0.006, 0.001)
    sim = Simulation(freq_max=9e9, domain=domain, boundary="pec", dx=0.001)
    grid = Grid(9e9, domain, dx=0.001, cpml_layers=0)
    result = Result(None, samples, np.array([[[0.25j]]]), np.array([5e9]), grid=grid)
    path = tmp_path / "report.json"

    save_experiment_report(path, sim, result)

    report = json.loads(path.read_text())
    assert report["grid"]["shape"] == list(grid.shape)
    assert report["grid"]["dx"] == grid.dx
    assert report["grid"]["dt"] == grid.dt
    assert report["time_series"]["shape"] == list(samples.shape)
    value = report["time_series"]["peak"]
    if peak is None:
        assert value is None
    else:
        assert isinstance(value, float) and value == peak


@pytest.mark.parametrize("writer", [export_geometry_json, save_experiment_report])
@pytest.mark.parametrize("previous", [None, b'{"previous": true}\n'], ids=["absent", "existing"])
@pytest.mark.parametrize("error", [TimeoutError, TypeError, ValueError])
def test_failed_json_export_preserves_destination(tmp_path, writer, previous, error):
    path = tmp_path / "report.json"
    if previous is not None:
        path.write_bytes(previous)

    failure = error("metadata conversion failed")

    class Metadata:
        reads = 0

        def __str__(self):
            self.reads += 1
            if self.reads == 1:
                raise failure
            return "retried"

    value = Metadata()
    if error is ValueError:
        value = []
        value.append(value)

    class Shape:
        def bounding_box(self):
            return (0.001,) * 3, (0.004, 0.004, value)

    sim = Simulation(freq_max=5e9, domain=(0.01,) * 3, boundary="pec", dx=0.001)
    if writer is export_geometry_json:
        sim.add(Shape(), material="pec")
        kwargs = {}
    else:
        result = Result(None, np.array([[1.0]]), None, None)
        kwargs = {"result": result, "extra": {"note": value}}

    with pytest.raises(error) as caught:
        writer(path, sim, **kwargs)

    if error is ValueError:
        assert "Circular reference" in str(caught.value)
    else:
        assert caught.value is failure
        assert value.reads == 1
    if previous is not None:
        assert path.read_bytes() == previous
    assert set(tmp_path.iterdir()) == ({path} if previous is not None else set())


def test_geometry_json_uses_one_bounds_snapshot_per_entry(tmp_path):
    class Moving:
        reads = calls = 0

        @property
        def bounding_box(self):
            self.reads += 1
            return self.snapshot

        def snapshot(self):
            self.calls += 1
            if self.calls == 1:
                return (0.001,) * 3, (0.003,) * 3
            return (0.005,) * 3, (0.007,) * 3

    shape = Moving()
    sim = Simulation(freq_max=5e9, domain=(0.01,) * 3, boundary="pec", dx=0.001)
    for entry in (shape, object(), shape):
        sim.add(entry, material="pec")
    path = tmp_path / "geometry.json"
    export_geometry_json(path, sim)

    entries = json.loads(path.read_text())["geometry"]
    assert [e["bbox"] for e in entries] == [
        [[0.001] * 3, [0.003] * 3],
        None,
        [[0.005] * 3, [0.007] * 3],
    ]
    assert (shape.reads, shape.calls) == (2, 2)


@pytest.mark.parametrize("existing", [False, True])
def test_geometry_json_preserves_destination_on_unreadable_bounds(tmp_path, existing):
    failure = AttributeError("bounds unavailable")

    class Shape:
        @property
        def bounding_box(self):
            raise failure

    sim = Simulation(freq_max=5e9, domain=(0.01,) * 3, boundary="pec", dx=0.001)
    sim.add(Shape(), material="pec")
    path = tmp_path / "geometry.json"
    previous = b'{"previous": true}\n'
    if existing:
        path.write_bytes(previous)

    with pytest.raises(AttributeError) as caught:
        export_geometry_json(path, sim)
    assert caught.value is failure
    assert set(tmp_path.iterdir()) == ({path} if existing else set())
    if existing:
        assert path.read_bytes() == previous
