"""Run the exported S extraction on circuits and compare with their closed forms."""

import json
import sys
from types import ModuleType

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import design_to_dict, emit_openems_script


PULSE = GaussianPulse(f0=3.2e9, bandwidth=0.7)
FREQS = np.array([2.8e9, 3.6e9])
SERIES = 11.0
LINE_OHM = 60.0
FEEDS_M = (0.012, 0.072)
WAVENUMBER = 2 * np.pi * FREQS / 2e8


class _Port:
    """A lumped port of a series resistor between two ports, driven by two volts behind its own resistor."""

    def __init__(self, network, number, resistance, excite):
        self.network, self.number, self.resistance, self.active = network, number, resistance, bool(excite)
        network.ports.append(self)

    def _pair(self):
        return sorted(self.network.ports, key=lambda p: not p.active)

    def CalcPort(self, path, freqs):
        source, load = self._pair()
        current = 2.0 / (source.resistance + SERIES + load.resistance)
        voltage = current * (load.resistance + (SERIES if self.active else 0))
        self.Z_ref = self.resistance
        self.uf_inc = np.full(freqs.shape, (voltage + self.Z_ref * (current if self.active else -current)) / 2)
        self.uf_ref = voltage - self.uf_inc


class _Strip(_Port):
    """openEMS's MSLPort at the ends of one lossless line of ``LINE_OHM``.

    What this assumes of openEMS's ``ports.py``: ``Feed_R`` stands across the strip at ``start`` of every
    port, driven or not, and only the excitation depends on ``excite``. So an undriven port sends a wave
    back whenever ``Feed_R`` is not the line impedance. ``uf_inc`` runs from ``start`` to ``stop``,
    ``Z_ref`` and ``beta`` are those of the line, and all are read ``measplane_shift`` drawing units
    inside ``start``.
    """

    def __init__(self, csx, *, port_nr, start, stop, excite, Feed_R, **kwargs):
        super().__init__(csx, port_nr, Feed_R, excite)
        self.measplane_shift = abs(stop[0] - start[0]) / 2

    def CalcPort(self, path, freqs):
        source, load = self._pair()
        length, inside = FEEDS_M[1] - FEEDS_M[0], self.measplane_shift * 1e-3
        echo = (load.resistance - LINE_OHM) / (load.resistance + LINE_OHM) * np.exp(-2j * WAVENUMBER * length)
        launched = 2 / ((1 + echo) + source.resistance * (1 - echo) / LINE_OHM)
        x = inside if self.active else length - inside
        waves = [launched * np.exp(-1j * WAVENUMBER * x), launched * echo * np.exp(1j * WAVENUMBER * x)]
        self.uf_inc, self.uf_ref = waves if self.active else waves[::-1]
        self.Z_ref, self.beta = np.full(freqs.shape, LINE_OHM + 0j), WAVENUMBER + 0j


class _Direct(_Port):
    """A port whose S(received, driven) is received/100 + driven/10000."""

    def CalcPort(self, path, freqs):
        driven = self._pair()[0].number
        self.Z_ref = self.resistance
        self.uf_inc = np.full(freqs.shape, 1. if self.active else 0.)
        self.uf_ref = np.full(freqs.shape, self.number / 100 + driven / 10000)


class _Stub:
    lumped = _Port

    def __init__(self, **kwargs):
        self.ports = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self

    def AddLumpedPort(self, number, resistance, *args, excite, **kwargs):
        return self.lumped(self, number, resistance, excite)


def _script(ohms, *, strips, driven=(1, 2)):
    sim = Simulation(freq_max=6e9, domain=(0.084, 0.018, 0.008), dx=0.001, boundary="pec")
    if strips:
        sim.add(Box((FEEDS_M[0], .007, .002), (FEEDS_M[1], .011, .002)), material="pec")
    for number, (x, ohm) in enumerate(zip(FEEDS_M, ohms), 1):
        kwargs = dict(impedance=ohm, waveform=PULSE, excite=number in driven)
        if strips:
            sim.add_msl_port((x, 0.009, 0.0), width=0.004, height=0.002,
                             direction=("-x" if number == 2 else "+x"), **kwargs)
        else:
            sim.add_port((x, 0.009, 0.0), "ez", **kwargs)
    return emit_openems_script(design_to_dict(sim), freqs_hz=FREQS)


def _run(script, monkeypatch, tmp_path, lumped=_Port):
    stub = type("Stub", (_Stub,), {"lumped": lumped})
    for name, symbol, factory in (
        ("openEMS.openEMS", "openEMS", stub),
        ("CSXCAD.CSXCAD", "ContinuousStructure", stub),
        ("openEMS.ports", "MSLPort", _Strip),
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


def _line_between(z1, z2):
    """S of the line between its feed planes, at the impedances z1 and z2."""
    angle = WAVENUMBER * (FEEDS_M[1] - FEEDS_M[0])
    a = d = np.cos(angle)
    b, c = 1j * LINE_OHM * np.sin(angle), 1j * np.sin(angle) / LINE_OHM
    total = a * z2 + b + c * z1 * z2 + d * z1
    through = 2 * np.sqrt(z1 * z2) / total
    return {"S11": (a * z2 + b - c * z1 * z2 - d * z1) / total, "S21": through, "S12": through,
            "S22": (d * z1 + b - c * z1 * z2 - a * z2) / total}


def test_lumped_ports_of_unequal_impedance(monkeypatch, tmp_path):
    z1, z2 = 18.0, 162.0
    payload = _run(_script((z1, z2), strips=False), monkeypatch, tmp_path)
    total = z1 + z2 + SERIES
    for key in ("S12", "S21"):
        np.testing.assert_allclose(_s(payload, key), 2 * np.sqrt(z1 * z2) / total, atol=1e-13)
    np.testing.assert_allclose(_s(payload, "S11"), 1 - 2 * z1 / total, atol=1e-13)
    np.testing.assert_allclose(_s(payload, "S22"), 1 - 2 * z2 / total, atol=1e-13)


@pytest.mark.parametrize("driven", [(1, 2), (1,), (2,)])
@pytest.mark.parametrize("ohms", [(50.0, 50.0), (50.0, 75.0)])
def test_a_line_that_does_not_match_its_ports(monkeypatch, tmp_path, ohms, driven):
    """A 60 ohm line has S11 of its own at 50 ohm ports. The wave its far resistor sends back is not part of it."""
    payload = _run(_script(ohms, strips=True, driven=driven), monkeypatch, tmp_path)
    exact = _line_between(*ohms)
    assert set(payload["s_matrix"]) == {f"S{received}{drive}" for received in (1, 2) for drive in driven}
    for key in payload["s_matrix"]:
        np.testing.assert_allclose(_s(payload, key), exact[key], atol=1e-12)
    for number, ohm in enumerate(ohms, 1):
        reference = payload["port_references"][str(number)]
        assert reference["declared_ohm"] == ohm
        np.testing.assert_allclose(reference["openems_by_drive"][str(driven[0])]["z_ref_real_ohm"], LINE_OHM)


def test_a_port_on_a_magnetic_wall_is_listed_at_its_declared_impedance(monkeypatch, tmp_path):
    sim = Simulation(freq_max=6e9, domain=(0.020, 0.010, 0.008), dx=0.001,
                     boundary=BoundarySpec(x="pec", y=Boundary(lo="pmc", hi="pec"), z="pec"))
    for x in (0.004, 0.015):
        sim.add_port((x, 0, 0.003), "ez", impedance=70.0, waveform=PULSE)
    script = emit_openems_script(design_to_dict(sim), freqs_hz=FREQS)
    reference = _run(script, monkeypatch, tmp_path)["port_references"]["1"]
    assert (reference["declared_ohm"], reference["exported_ohm"]) == (70, 140)
    assert "Port 1 uses the declared impedance 70 ohm. It is drawn as 140 ohm" in " ".join(script.split())


def test_every_s_parameter_of_eleven_ports_has_a_name(monkeypatch, tmp_path):
    sim = Simulation(freq_max=6e9, domain=(0.030, 0.010, 0.008), dx=0.001, boundary="pec")
    for number in range(1, 12):
        sim.add_port((0.002 * number, 0.005, 0.003), "ez", impedance=50.0, waveform=PULSE)
    payload = _run(emit_openems_script(design_to_dict(sim), freqs_hz=FREQS), monkeypatch, tmp_path, _Direct)
    assert len(payload["s_matrix"]) == 121
    np.testing.assert_allclose(_s(payload, "S1_11"), 0.0111)
    np.testing.assert_allclose(_s(payload, "S11_1"), 0.1101)
