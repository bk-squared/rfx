"""Check the exported S-matrix against a series resistor between unequal ports."""

import json
import sys
from types import ModuleType

import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx.interop import design_to_dict, emit_openems_script


_DECLARED = (18.0, 162.0)
_LINE = (np.array([32 + 3j, 54 - 2j]), np.array([87 - 6j, 73 + 4j]))
_SERIES = 11.0


class _Port:
    def __init__(self, network, number, z, excite):
        self.network = network
        self.number = number
        self.Z_ref = z
        self.active = bool(excite)
        network.ports.append(self)

    def CalcPort(self, path, freqs):
        """Solve the series circuit with a two-volt source at the active port."""
        source, load = sorted(self.network.ports, key=lambda p: not p.active)
        current = 2.0 / (source.Z_ref + _SERIES + load.Z_ref)
        voltage = current * (load.Z_ref + (_SERIES if self.active else 0))
        signed_current = current if self.active else -current
        self.uf_inc = np.broadcast_to((voltage + self.Z_ref * signed_current) / 2, freqs.shape)
        self.uf_ref = voltage - self.uf_inc


class _Stub:
    def __init__(self, **kwargs):
        self.ports = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self

    def AddLumpedPort(self, number, resistance, *args, excite, **kwargs):
        return _Port(self, number, resistance, excite)


def _microstrip(csx, *, port_nr, excite, **kwargs):
    return _Port(csx, port_nr, _LINE[port_nr - 1], excite)


def _script(msl, complete):
    sim = Simulation(freq_max=6e9, domain=(0.084, 0.018, 0.008), dx=0.001, boundary="pec")
    pulse = GaussianPulse(f0=3.2e9, bandwidth=0.7)
    for index, x in enumerate((0.012, 0.072)):
        position = (x, 0.009, 0.0)
        kwargs = dict(impedance=_DECLARED[index], waveform=pulse, excite=complete or index == 1)
        if msl:
            sim.add_msl_port(position, width=0.004, height=0.002,
                             direction=("-x" if index else "+x"), **kwargs)
        else:
            sim.add_port(position, "ez", **kwargs)
    return emit_openems_script(design_to_dict(sim), freqs_hz=[2.8e9, 3.6e9])


def _run(script, monkeypatch, tmp_path):
    for name, symbol, factory in (
        ("openEMS.openEMS", "openEMS", _Stub),
        ("CSXCAD.CSXCAD", "ContinuousStructure", _Stub),
        ("openEMS.ports", "MSLPort", _microstrip),
    ):
        module = ModuleType(name)
        setattr(module, symbol, factory)
        monkeypatch.setitem(sys.modules, name, module)
    output = tmp_path / "result.json"
    scope = {"__name__": "emitted"}
    exec(script, scope)
    scope["main"](["--sim-dir", str(tmp_path / "run"), "--output", str(output)])
    return json.loads(output.read_text())


def _s(payload, key):
    return np.array([complex(*pair) for pair in payload["s_matrix"][key]])


@pytest.mark.parametrize("msl", [False, True])
def test_power_waves_at_declared_impedances(monkeypatch, tmp_path, msl):
    script = _script(msl, complete=True)
    payload = _run(script, monkeypatch, tmp_path)
    z1, z2 = _DECLARED
    total = z1 + z2 + _SERIES
    for key in ("S12", "S21"):
        np.testing.assert_allclose(_s(payload, key), 2 * np.sqrt(z1 * z2) / total, atol=1e-13)
    np.testing.assert_allclose(_s(payload, "S11"), 1 - 2 * z1 / total, atol=1e-13)
    np.testing.assert_allclose(_s(payload, "S22"), 1 - 2 * z2 / total, atol=1e-13)
    for number, z in enumerate(_DECLARED, 1):
        ref = payload["port_references"][str(number)]
        assert ref["s_reference"] == "declared"
        assert ref["declared_ohm"] == z
        assert f"Port {number} uses the declared impedance" in script.split('"""')[1]


def test_partial_msl_column_keeps_the_line_references(monkeypatch, tmp_path):
    script = _script(msl=True, complete=False)
    payload = _run(script, monkeypatch, tmp_path)
    receiver, driver = _LINE
    total = driver + receiver + _SERIES
    assert set(payload["s_matrix"]) == {"S12", "S22"}
    expected = 2 * receiver / total * np.sqrt(driver.real / receiver.real)
    np.testing.assert_allclose(_s(payload, "S12"), expected, atol=1e-13)
    np.testing.assert_allclose(_s(payload, "S22"), 1 - 2 * driver / total, atol=1e-13)
    for number, line in enumerate(_LINE, 1):
        ref = payload["port_references"][str(number)]
        assert ref["s_reference"] == "line"
        measured = ref["openems_by_drive"]["2"]
        np.testing.assert_allclose(measured["z_ref_real_ohm"], line.real)
        np.testing.assert_allclose(measured["z_ref_imag_ohm"], line.imag)
        assert f"Port {number} uses the openEMS line impedance" in script.split('"""')[1]
