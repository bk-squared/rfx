"""Unsupported per-port Kottke media refuse before the first field step."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxUnsupported
from rfx.stepping import uniform_loop


class _StepReached(BaseException):
    """Signal that a control reached its prescribed boundary before stepping."""


def _guide(eps_r=1, *, local=False):
    sim = Simulation(
        freq_max=12e9, domain=(.12, .024, .012), dx=.002,
        cpml_layers=8, boundary={"x": "cpml", "y": "pec", "z": "pec"},
    )
    if eps_r != 1:
        sim.add_material("fill", eps_r=eps_r)
        lo, hi = ((.052, .058) if local else (-.02, .14))
        sim.add(Box((lo, -.02, -.02), (hi, .044, .032)), material="fill")
    for position, direction, name in ((.02, "+x", "left"), (.10, "-x", "right")):
        sim.add_waveguide_port(
            position, direction=direction, name=name, mode=(1, 0),
            freqs=np.array([8e9, 10e9]), f0=9e9,
        )
    return sim


def _stop_before_step(*args, **kwargs):
    raise _StepReached


@pytest.mark.parametrize("route", ["compute_waveguide_s_matrix", "compute_s_matrix"])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("local", [False, True])
def test_kottke_unrepresented_reference_refused_before_step(monkeypatch, route, index, local):
    device = _guide()
    references = [_guide(), _guide()]
    references[index] = _guide(4, local=local)
    monkeypatch.setattr(uniform_loop, "run", _stop_before_step)
    with pytest.raises(RfxUnsupported) as raised:
        getattr(device, route)(
            n_steps=2, normalize="flux", subpixel_smoothing="kottke_pec",
            port_reference_sims=references,
        )
    message = str(raised.value)
    for expected in (f"port_reference_sims[{index}]", "kottke_pec",
                     "Per-port reference dielectrics outside that shared medium are unsupported.",
                     "eps_r=[4.0]", "port medium eps_r=1", "each reference port section",
                     "matched straight reference guide", "not a validated remedy",
                     "homogeneous straight guide", "omit port_reference_sims",
                     "not a junction remedy", "subpixel_smoothing=False"):
        assert expected in message
    assert "#3125" not in message


def _stop_after_setup(monkeypatch):
    """Run the real setup checks, then stop before any field step."""
    build_setup = uniform_loop._build_step_setup

    def checked_setup(*args, **kwargs):
        build_setup(*args, **kwargs)
        raise _StepReached

    monkeypatch.setattr(uniform_loop, "_build_step_setup", checked_setup)


@pytest.mark.parametrize("device_eps", [1, 4])
def test_matching_medium_completes_runner_setup(monkeypatch, device_eps):
    device = _guide(device_eps)
    references = [_guide(device_eps), _guide(device_eps)]
    _stop_after_setup(monkeypatch)
    with pytest.raises(_StepReached):
        device.compute_waveguide_s_matrix(
            n_steps=2, normalize="flux", subpixel_smoothing="kottke_pec",
            port_reference_sims=references,
        )


def test_smoothing_off_bypasses_kottke_guard_before_section_checks(monkeypatch):
    device = _guide()
    references = [_guide(4), _guide(4)]
    monkeypatch.setattr(uniform_loop, "run", _stop_before_step)
    with pytest.raises(_StepReached):
        device.compute_waveguide_s_matrix(
            n_steps=2, normalize="flux", subpixel_smoothing=False,
            port_reference_sims=references,
        )


def _three_port_guide(*, local=False):
    """Use disjoint boundary apertures of a PEC-walled T junction."""
    sim = Simulation(
        freq_max=10e9, domain=(.12, .12, .02), dx=.002,
        boundary={"x": "cpml", "y": "cpml", "z": "pec"}, cpml_layers=10,
    )
    for lo, hi in (((0., 0., 0.), (.12, .04, .02)),
                   ((0., .08, 0.), (.04, .12, .02)),
                   ((.08, .08, 0.), (.12, .12, .02))):
        sim.add(Box(lo, hi), material="pec")
    if local:
        sim.add_material("local dielectric", eps_r=4.)
        sim.add(Box((.052, .052, 0.), (.058, .058, .02)), material="local dielectric")
    common = dict(mode=(1, 0), freqs=np.array([8e9, 10e9]), f0=9e9,
                  z_range=(0., .02), ref_offset=3, probe_offset=15)
    sim.add_waveguide_port(.01, y_range=(.04, .08), direction="+x", name="left", **common)
    sim.add_waveguide_port(.11, y_range=(.04, .08), direction="-x", name="right", **common)
    sim.add_waveguide_port(.11, x_range=(.04, .08), direction="-y", name="top", **common)
    return sim


@pytest.mark.parametrize("route", ["compute_waveguide_s_matrix", "compute_s_matrix"])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_three_port_local_reference_refused_before_step(monkeypatch, route, index):
    device = _three_port_guide()
    references = [_three_port_guide(local=port == index) for port in range(3)]
    monkeypatch.setattr(uniform_loop, "run", _stop_before_step)
    with pytest.raises(RfxUnsupported) as raised:
        getattr(device, route)(
            n_steps=2, normalize="flux", subpixel_smoothing="kottke_pec",
            port_reference_sims=references,
        )
    message = str(raised.value)
    for expected in (f"port_reference_sims[{index}]", "eps_r=[4.0]",
                     "port medium eps_r=1",
                     "Per-port reference dielectrics outside that shared medium are unsupported."):
        assert expected in message
    assert "#3125" not in message


@pytest.mark.parametrize("route", ["compute_waveguide_s_matrix", "compute_s_matrix"])
def test_three_port_matching_medium_completes_runner_setup(monkeypatch, route):
    device = _three_port_guide()
    references = [_three_port_guide() for _ in range(3)]
    _stop_after_setup(monkeypatch)
    with pytest.raises(_StepReached):
        getattr(device, route)(
            n_steps=2, normalize="flux", subpixel_smoothing="kottke_pec",
            port_reference_sims=references,
        )
