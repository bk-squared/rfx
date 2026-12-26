"""Fast CPU contracts for the installed CLI entry points and their artifacts."""

import importlib
import json
from pathlib import Path
import time
import tomllib

import h5py
import jax
import numpy as np
import pytest

from rfx.cli import main


@pytest.fixture
def tiny_config(tmp_path):
    path = tmp_path / "tiny.yaml"
    path.write_text("""\
frequency: {freq_max: 10000000000.0}
domain: [0.008, 0.008, 0.008]
dx: 0.002
boundary: pec
sources:
  - type: source
    position: [0.004, 0.004, 0.004]
    component: ez
    amplitude_kind: field
    waveform: {type: gaussian_pulse, f0: 5000000000.0, bandwidth: 0.8}
probes:
  - position: [0.004, 0.004, 0.004]
    component: ez
execution: {n_steps: 4, compute_s_params: false}
""", encoding="utf-8")
    return path


def test_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "{run,plot,export-geometry}" in capsys.readouterr().out


def test_export_geometry_writes_declared_shapes(tiny_config, tmp_path):
    with tiny_config.open("a", encoding="utf-8") as config:
        config.write("""\
materials:
  dielectric: {eps_r: 2.0}
geometry:
  - shape: box
    bounds: [[0.002, 0.002, 0.002], [0.004, 0.004, 0.004]]
    material: dielectric
""")
    output = tmp_path / "geometry.json"
    with jax.default_device(jax.devices("cpu")[0]):
        assert main(["export-geometry", str(tiny_config), "--output", str(output)]) == 0
    geometry = json.loads(output.read_text(encoding="utf-8"))
    assert geometry["geometry"] == [{
        "type": "Box",
        "material": "dielectric",
        "bbox": [[0.002, 0.002, 0.002], [0.004, 0.004, 0.004]],
    }]


def test_run_writes_probe_on_cpu(tiny_config, tmp_path):
    """Four cells per axis have five bounding nodes with PEC walls."""
    output = tmp_path / "result.h5"
    started = time.perf_counter()
    with jax.default_device(jax.devices("cpu")[0]):
        assert main(["run", str(tiny_config), "--output", str(output)]) == 0
    assert time.perf_counter() - started < 30.0
    assert output.is_file()
    with h5py.File(output, "r") as result:
        assert tuple(result["input"].attrs["grid_shape"]) == (5, 5, 5)
        probe = result["output/time_series"][:]
    assert probe.shape == (4, 1)
    assert np.isfinite(probe).all()
    assert np.any(probe != 0)


def _drawn_steps(result, tmp_path):
    """Plot a saved record from the command line; the first drawn time of each column, in time steps."""
    import matplotlib.pyplot as plt

    assert main(["plot", str(result), "--quantity", "time_series", "--out", str(tmp_path / "record.png")]) == 0
    with h5py.File(result, "r") as saved:
        dt_ns, record = saved["input"].attrs["dt"] * 1e9, saved["output/time_series"][:]
    figure = plt.gcf()
    lines = figure.axes[0].lines
    for line, column in zip(lines, record.T, strict=True):
        np.testing.assert_array_equal(line.get_ydata(), column)
    starts = [line.get_xdata()[0] / dt_ns for line in lines]
    plt.close(figure)
    return starts


def test_plot_name_without_a_suffix_becomes_a_png(tmp_path):
    with h5py.File(tmp_path / "record.h5", "w") as saved:
        saved.create_group("input").attrs["dt"] = 1e-12
        saved.create_dataset("output/time_series", data=np.zeros((5, 1)))
    record, figure = str(tmp_path / "record.h5"), str(tmp_path / "figure")
    assert main(["plot", record, "--quantity", "time_series", "--out", figure]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["figure.png", "record.h5"]


def test_saved_magnetic_probe_is_drawn_half_a_step_before_the_electric_one(tiny_config, tmp_path, capsys):
    text = tiny_config.read_text(encoding="utf-8")
    probe = "  - position: [0.004, 0.004, 0.004]\n    component: ez\nexecution"
    assert probe in text
    tiny_config.write_text(text.replace(probe, probe.replace("execution", "  - position: [0.002, 0.004, 0.004]\n    component: hy\nexecution")), encoding="utf-8")
    output = tmp_path / "result.h5"
    with jax.default_device(jax.devices("cpu")[0]):
        assert main(["run", str(tiny_config), "--output", str(output)]) == 0
    np.testing.assert_allclose(_drawn_steps(output, tmp_path), [1.0, 0.5], rtol=1e-12)
    assert "does not name its probe components" not in capsys.readouterr().err

    with h5py.File(output, "a") as saved:
        del saved["output/time_series"].attrs["components"]
    np.testing.assert_allclose(_drawn_steps(output, tmp_path), [1.0, 1.0], rtol=1e-12)
    assert "does not name its probe components" in capsys.readouterr().err


@pytest.mark.source_scan
def test_project_scripts_resolve_to_callables():
    project = Path(__file__).resolve().parents[3] / "pyproject.toml"
    with project.open("rb") as config:
        scripts = tomllib.load(config)["project"]["scripts"]
    assert scripts == {
        "rfx": "rfx.cli:main",
        "rfx-dashboard": "rfx.dashboard.cli:main",
        "rfx-diagnose": "_rfx_diagnose:main",
    }
    for target in scripts.values():
        module, name = target.split(":")
        assert callable(getattr(importlib.import_module(module), name)), target
