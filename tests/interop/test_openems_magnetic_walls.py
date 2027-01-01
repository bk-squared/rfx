"""Magnetic walls of the exported openEMS script against the declared faces."""

import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import UnsupportedDesignFeature, design_to_dict, plan_openems_projection

PULSE = GaussianPulse(f0=5.1e9, bandwidth=.7)


def _box(cell, lo, hi, graded=False, width=.018):
    profile = None
    if graded:
        ends = np.full(round(.006 / cell), cell)
        profile = np.concatenate([ends, np.full(round(.012 / cell), cell / 2), ends])
    sim = Simulation(freq_max=9e9, domain=(.016, width, .006), dx=cell, dy_profile=profile,
                     boundary=BoundarySpec(x="pec", y=Boundary(lo=lo, hi=hi), z="pec"))
    sim.add_material("filling", eps_r=2.2)
    return sim


def _plan(sim, **kwargs):
    return plan_openems_projection(design_to_dict(sim), **kwargs)


def _lowest_wavenumber(lines, lo, hi):
    """Lowest standing wave between openEMS's own walls on the given mesh lines, in rad/mm."""
    step = np.diff(lines)
    live = np.ones(len(step), bool)
    live[0], live[-1] = lo != "PMC", hi != "PMC"
    dual = np.convolve(step, [.5, .5], "full")
    stiffness = np.zeros((len(lines), len(lines)))
    for i in np.flatnonzero(live):
        stiffness[i:i + 2, i:i + 2] += np.array([[1, -1], [-1, 1]]) / step[i]
    inner = slice(1, -1)
    scale = 1 / np.sqrt(dual[inner])
    values = np.linalg.eigvalsh(scale[:, None] * stiffness[inner, inner] * scale)
    return np.sqrt(values[values > 1e-6][0])


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("lo, hi, quarters", [("pmc", "pec", 1), ("pec", "pmc", 1), ("pmc", "pmc", 2),
                                              ("pec", "pec", 2)])
def test_standing_wave_fits_the_declared_width_to_second_order(lo, hi, quarters, graded):
    """The second difference of a wave k on cells h is off by (kh)^2/24; a mesh with two cell sizes gets half more."""
    exact = quarters * np.pi / 2 / 18
    for cell in (.002, .001, .0005):
        sim = _box(cell, lo, hi, graded)
        sim.add_port((.006, .008, .002), "ez", impedance=60., waveform=PULSE)
        lines = np.array(_plan(sim).mesh_lines_mm["y"])
        error = abs(_lowest_wavenumber(lines, lo.upper(), hi.upper()) / exact - 1)
        assert error < 1.5 * (exact * 1e3 * cell) ** 2 / 24


def test_what_touches_the_wall_reaches_the_mesh_end_and_the_rest_stays():
    sim = _box(.001, "pmc", "pmc")
    sim.add(Box((.001, 0, .001), (.004, .018, .003)), material="filling")
    sim.add(Box((.005, .001, .001), (.008, .017, .003)), material="filling")
    sim.add(Box((.009, .015, .003), (.012, .018, .003)), material="pec")
    sim.add(Cylinder((.012, 0, .003), radius=.002, height=.004, axis="z"), material="pec")
    sim.add_port((.006, .008, .004), "ez", impedance=60., waveform=PULSE)
    plan = _plan(sim)
    through, short, sheet, pin = plan.geometry
    assert (through.start_mm[1], through.stop_mm[1]) == pytest.approx((-.5, 18.5))
    assert (short.start_mm[1], short.stop_mm[1]) == pytest.approx((1, 17))
    assert (sheet.start_mm[1], sheet.stop_mm[1]) == pytest.approx((15, 18.5))
    assert pin.start_mm[1] == pin.stop_mm[1] == 0
    assert plan.mesh_lines_mm["y"][:3] == pytest.approx((-.5, .5, 1))
    assert plan.ports[0].impedance == 60


def test_ports_on_the_wall_hold_their_half_of_the_symmetric_port():
    sim = _box(.001, "pmc", "pec")
    for x in (.004, .011):
        sim.add_port((x, 0, .001), "ez", impedance=60., waveform=PULSE, extent=.003)
    plan = _plan(sim)
    for port in plan.ports:
        assert port.impedance == 120
        assert port.start_mm[1] == port.stop_mm[1] == .5
        assert .5 in plan.mesh_lines_mm["y"]
    sim.add_port((.007, .009, .001), "ez", impedance=60., waveform=PULSE)
    with pytest.raises(UnsupportedDesignFeature, match="on and off a magnetic wall"):
        _plan(sim)


def test_run_length_covers_the_same_time_with_the_half_cells():
    steps = []
    for lo in ("pec", "pmc"):
        sim = _box(.001, lo, "pec")
        sim.add_port((.006, .008, .002), "ez", impedance=60., waveform=PULSE)
        steps.append(_plan(sim, num_periods=40).n_timesteps)
    assert steps[1] / steps[0] == pytest.approx(np.sqrt(6 / 3), rel=.01)


def _walled(first, second, **walls):
    sim = Simulation(freq_max=9e9, domain=(.012, .010, .008), dx=.001,
                     boundary=BoundarySpec(**{"x": "pec", "y": "pec", "z": "pec", **walls}))
    for position in (first, second):
        sim.add_port(position, "ez", impedance=60., waveform=PULSE)
    return sim


def test_ports_must_stand_on_the_same_walls():
    """Driving a port beside the other's wall drives its mirror image too, which doubles S21."""
    half = Boundary(lo="pmc", hi="pec")
    with pytest.raises(UnsupportedDesignFeature, match="on and off a magnetic wall"):
        _plan(_walled((.004, 0, .003), (0, .005, .003), x=half, y=half))
    opposite = _plan(_walled((.004, 0, .003), (.008, .010, .003), y="pmc"))
    assert [port.impedance for port in opposite.ports] == [120, 120]
    assert any("holds 1/2 of it" in note for note in opposite.approximations)


@pytest.mark.parametrize("graded", [False, True])
def test_half_a_microstrip_is_refused_by_name(graded):
    sim = _box(.001, "pmc", "pec", graded)
    sim.add(Box((0, 0, .001), (.016, .001, .001)), material="pec")
    sim.add_msl_port((.003, 0, 0), width=.002, height=.001, direction="+x", impedance=50., waveform=PULSE)
    with pytest.raises(UnsupportedDesignFeature, match="on the magnetic wall y-lo"):
        _plan(sim)


@pytest.mark.parametrize("add, reason", [
    (lambda s: s.add(Box((.002, 0, .001), (.006, 0, .004)), material="pec"), "magnetic wall y-lo"),
    (lambda s: s.add(Box((.002, .0004, .001), (.006, .0004, .004)), material="pec"), "magnetic wall y-lo"),
    (lambda s: s.add(Cylinder((.004, 0, .003), radius=.0003, height=.004, axis="z"), material="pec"),
     "thinner than one cell"),
    (lambda s: s.add_port((.009, 0, .003), "ey", impedance=60., waveform=PULSE), "magnetic wall y-lo"),
], ids=["sheet", "sheet snapped onto the wall", "wire", "normal port"])
def test_what_openems_cannot_hold_on_the_wall_is_refused(add, reason):
    sim = _box(.001, "pmc", "pec")
    sim.add_port((.006, .008, .002), "ez", impedance=60., waveform=PULSE)
    add(sim)
    with pytest.raises(UnsupportedDesignFeature, match=reason):
        _plan(sim)
