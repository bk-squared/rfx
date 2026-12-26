"""Each reference guide of a waveguide S-matrix is smoothed from its own shapes."""

import numpy as np
import pytest

from rfx import Box, Simulation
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


def _s(device, references, smoothing, steps):
    kw = {} if references is None else dict(port_reference_sims=references)
    return np.asarray(device.compute_waveguide_s_matrix(
        n_steps=steps, normalize="flux", subpixel_smoothing=smoothing, skip_preflight=True, **kw).s_params)


def test_a_dielectric_in_a_reference_guide_is_in_its_tensor():
    """The slab ends on nodes, so smoothing has nothing to average and must change no number."""
    device = _guide()
    references = [_guide(4, local=True), _guide(4, local=True)]
    plain, smoothed = _s(device, references, False, 500), _s(device, references, "kottke_pec", 500)
    np.testing.assert_allclose(smoothed, plain, rtol=0, atol=1e-4)
    assert np.abs(plain - _s(device, None, False, 500)).max() > 0.1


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


def _three_port_guide():
    """Use disjoint boundary apertures of a PEC-walled T junction."""
    sim = Simulation(
        freq_max=10e9, domain=(.12, .12, .02), dx=.002,
        boundary={"x": "cpml", "y": "cpml", "z": "pec"}, cpml_layers=10,
    )
    for lo, hi in (((0., 0., 0.), (.12, .04, .02)),
                   ((0., .08, 0.), (.04, .12, .02)),
                   ((.08, .08, 0.), (.12, .12, .02))):
        sim.add(Box(lo, hi), material="pec")
    common = dict(mode=(1, 0), freqs=np.array([8e9, 10e9]), f0=9e9,
                  z_range=(0., .02), ref_offset=3, probe_offset=15)
    sim.add_waveguide_port(.01, y_range=(.04, .08), direction="+x", name="left", **common)
    sim.add_waveguide_port(.11, y_range=(.04, .08), direction="-x", name="right", **common)
    sim.add_waveguide_port(.11, x_range=(.04, .08), direction="-y", name="top", **common)
    return sim


def _straight_arm(top):
    """The guide that one arm of the junction continues; the ports of the other arms end in closed pockets."""
    sim = _three_port_guide()
    sim.add(Box((.04, .08, 0.), (.08, .084, .02)) if not top else Box((.036, .04, 0.), (.04, .08, .02)), material="pec")
    if top:
        sim.add(Box((.08, .04, 0.), (.084, .08, .02)), material="pec")
    return sim


@pytest.mark.parametrize("own", (False, True), ids=("default-reference", "own-references"))
def test_metal_drawn_on_mesh_lines_gives_the_s_matrix_of_no_smoothing(own):
    """The metal of each reference guide is its own. With one tensor for all, the drawn walls of the references were
    missing and S was off by 0.6. The top arm's own reference ends in a wall, so that case is read before its echo:
    a part of the pulse has then passed the junction, and the largest |S| of the unfinished record is 0.18."""
    references = [_straight_arm(False), _straight_arm(False), _straight_arm(True)] if own else None
    plain, smoothed = (_s(_three_port_guide(), references, how, 300 if own else 1500) for how in (False, "kottke_pec"))
    np.testing.assert_allclose(smoothed, plain, rtol=0, atol=1e-4)
    if own:
        assert np.abs(plain).max() == pytest.approx(0.18, abs=0.02)
    else:
        np.testing.assert_allclose((np.abs(plain) ** 2).sum(axis=0), 1., atol=.01)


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
