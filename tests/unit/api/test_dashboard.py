"""Tests for the rfx dashboard module.

The dashboard depends on streamlit which may not be installed in the
test environment. These tests verify that the module structure is sound
and that the non-Streamlit utility code works correctly.
"""

from __future__ import annotations

import runpy
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest


def test_geometry_entry_dataclass():
    """GeometryEntry should behave as a standard dataclass."""
    from rfx.dashboard.components import GeometryEntry

    entry = GeometryEntry(
        shape_type="Box",
        material="fr4",
        params={"corner_lo": (0, 0, 0), "corner_hi": (0.05, 0.05, 0.001)},
    )
    assert entry.shape_type == "Box"
    assert entry.material == "fr4"
    assert "corner_lo" in entry.params


def test_port_entry_dataclass():
    """PortEntry should store port configuration."""
    from rfx.dashboard.components import PortEntry

    port = PortEntry(
        position=(0.025, 0.025, 0.0016),
        component="ez",
        impedance=50.0,
        f0_ghz=2.5,
        bandwidth=0.8,
    )
    assert port.impedance == 50.0
    assert port.f0_ghz == 2.5


def test_probe_entry_dataclass():
    """ProbeEntry should store probe configuration."""
    from rfx.dashboard.components import ProbeEntry

    probe = ProbeEntry(
        position=(0.03, 0.03, 0.0016),
        component="ez",
    )
    assert probe.component == "ez"


def test_export_touchstone():
    """export_touchstone should produce valid Touchstone bytes.

    Touchstone files start with a comment or option line.
    """
    from rfx.dashboard.components import export_touchstone

    freqs = np.linspace(1e9, 4e9, 10)
    s_params = np.zeros((1, 1, 10), dtype=complex)
    s_params[0, 0, :] = -0.1 + 0.2j

    data = export_touchstone(s_params, freqs, port_z0=[50.0])
    assert isinstance(data, bytes)
    assert len(data) > 0
    text = data.decode("utf-8")
    TOUCHSTONE_OPTION_MARKER = "#"
    assert text.splitlines()[0].startswith(("!", TOUCHSTONE_OPTION_MARKER))
    assert any(line.startswith(TOUCHSTONE_OPTION_MARKER) for line in text.splitlines())


@pytest.mark.parametrize("port_z0", [[100.0], [25.0, 25.0], [50.0, 100.0]])
def test_export_touchstone_keeps_the_reference_of_each_port(tmp_path, port_z0):
    from rfx.dashboard.components import export_touchstone
    from rfx.io import read_touchstone_full

    n = len(port_z0)
    s_params = np.full((n, n, 3), 0.1 - 0.2j)
    path = tmp_path / f"port.s{n}p"
    path.write_bytes(export_touchstone(s_params, np.linspace(1e9, 4e9, 3), port_z0=port_z0))
    np.testing.assert_allclose(read_touchstone_full(path).reference, port_z0)


def test_export_touchstone_refuses_a_missing_reference():
    from rfx.dashboard.components import export_touchstone

    with pytest.raises(ValueError, match="1 reference impedances for 2 ports"):
        export_touchstone(np.zeros((2, 2, 1), dtype=complex), np.array([1e9]), port_z0=[75.0])


def test_smith_chart_hands_streamlit_a_figure(monkeypatch):
    from matplotlib.figure import Figure

    from rfx.dashboard import components

    st = MagicMock()
    monkeypatch.setattr(components, "_require_st", lambda: st)
    components.display_smith_chart(np.array([0.1 + 0.2j, -0.3j]), np.array([1e9, 2e9]))
    assert isinstance(st.pyplot.call_args.args[0], Figure)


def _page(monkeypatch, pressed, **numbers):
    from rfx.dashboard import components

    st = MagicMock(session_state={})
    st.columns.side_effect = lambda n: [st] * (n if isinstance(n, int) else len(n))
    st.tabs.side_effect = lambda names: [st] * len(names)
    st.selectbox.side_effect = lambda label, choices, key: choices[0]
    st.button.side_effect = lambda *a, key, **k: key in pressed
    st.number_input.side_effect = lambda *a, key, value, **k: numbers.get(key, value)
    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setattr(components, "_st", st)
    return st


def test_both_frequency_limits_reach_the_run(monkeypatch):
    import rfx

    class Asked(BaseException):
        pass

    def run(self, **options):
        raise Asked(options["s_param_freqs"])

    _page(monkeypatch, {"run_sim", "add_port"}, freq_min=3.9)
    monkeypatch.setattr(rfx.Simulation, "run", run)
    with pytest.raises(Asked) as asked:
        runpy.run_module("rfx.dashboard.app", run_name="__main__")
    freqs = asked.value.args[0]
    np.testing.assert_allclose(freqs[[0, -1]], [3.9e9, 4e9])


def test_results_stay_until_a_setting_changes(monkeypatch):
    pressed, numbers = {"run_sim", "add_port"}, {"n_steps": 20}
    st = _page(monkeypatch, pressed)
    st.number_input.side_effect = lambda *a, key, value, **k: numbers.get(key, value)

    def downloads():
        st.download_button.reset_mock()
        runpy.run_module("rfx.dashboard.app", run_name="__main__")
        assert not st.error.called, st.error.call_args
        return [call.kwargs["key"] for call in st.download_button.call_args_list]

    after_run = downloads()
    assert "dl_touchstone" in after_run and "dl_fields" in after_run
    pressed.clear()
    assert downloads() == after_run
    numbers["freq_max"] = 3.5
    assert downloads() == []
