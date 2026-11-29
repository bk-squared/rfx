"""Unsupported per-port Kottke media refuse before the first field step."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.stepping import uniform_loop


class _StepReached(BaseException):
    """Stop an admitted control at its first uniform runner without stepping."""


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
    with pytest.raises(NotImplementedError) as raised:
        getattr(device, route)(
            n_steps=2, normalize="flux", subpixel_smoothing="kottke_pec",
            port_reference_sims=references,
        )
    message = str(raised.value)
    for expected in (f"port_reference_sims[{index}]", "kottke_pec", "#3125",
                     "homogeneous filled", "omit port_reference_sims", "subpixel_smoothing=False"):
        assert expected in message


@pytest.mark.parametrize("device_eps,reference_eps,smoothing", [
    (1, 1, "kottke_pec"),
    (4, 4, "kottke_pec"),
    (1, 4, False),
])
def test_matching_medium_and_smoothing_off_remain_admitted(
    monkeypatch, device_eps, reference_eps, smoothing,
):
    device = _guide(device_eps)
    references = [_guide(reference_eps), _guide(reference_eps)]
    monkeypatch.setattr(uniform_loop, "run", _stop_before_step)
    with pytest.raises(_StepReached):
        device.compute_waveguide_s_matrix(
            n_steps=2, normalize="flux", subpixel_smoothing=smoothing,
            port_reference_sims=references,
        )
