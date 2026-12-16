"""JSON encoding failures leave existing exports and absent targets untouched."""

import numpy as np
import pytest

from rfx import Result, Simulation, export_geometry_json, save_experiment_report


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
