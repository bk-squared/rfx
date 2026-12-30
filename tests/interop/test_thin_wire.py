"""The declared PEC wire radius reaches each target in its length unit."""

import pytest

from rfx import PolylineWire
from rfx.interop import (design_to_dict, emit_openems_script, plan_cst_projection,
                         plan_hfss_projection, plan_meep_projection)
from tests.interop.test_interop_cst_emitter import _waveguide
from tests.interop.test_interop_meep_emitter import _cavity
from tests.interop.test_interop_openems_emitter import _cavity as port_cavity


def _document(sim):
    sim.add(PolylineWire(((.005, .005, .005), (.005, .005, .010)), .0001), material="pec")
    return design_to_dict(sim)


def test_openems():
    assert ".AddWire(" in (script := emit_openems_script(_document(port_cavity())))
    assert "radius=0.1," in script


def test_meep():
    plan = plan_meep_projection(_document(_cavity()))
    assert plan.objects[-1].radius == pytest.approx(.1)


@pytest.mark.parametrize("project", [plan_cst_projection, plan_hfss_projection])
def test_commercial(project):
    plan = project(_document(_waveguide()))
    assert plan.common.solids[-1].radius == pytest.approx(.1)


@pytest.mark.parametrize("project,scene", [(emit_openems_script, port_cavity),
                                          (plan_meep_projection, _cavity),
                                          (plan_cst_projection, _waveguide),
                                          (plan_hfss_projection, _waveguide)])
def test_filament_has_no_exportable_radius(project, scene):
    from rfx.interop import UnsupportedDesignFeature

    sim = scene()
    sim.add(PolylineWire(((.005, .005, .005), (.005, .005, .010)), 0.), material="pec")
    with pytest.raises(UnsupportedDesignFeature, match="polyline_wire radius"):
        project(design_to_dict(sim))


def _wire_dipole(arm):
    from rfx import GaussianPulse, Simulation

    sim = Simulation(freq_max=3e9, domain=(.12, .12, .16), dx=2e-3, boundary="cpml", cpml_layers=8)
    sim.add(PolylineWire(((.06, .06, .044), (.06, .06, .078)), 3e-4), material="pec")
    sim.add(PolylineWire(arm, 3e-4), material="pec")
    sim.add_port(position=(.06, .06, .078), component="ez", impedance=73., extent=.004,
                 waveform=GaussianPulse(f0=1.5e9, bandwidth=.8))
    return sim


@pytest.mark.parametrize("project", [plan_cst_projection, plan_hfss_projection])
@pytest.mark.parametrize("arm, stop_mm, touches", [
    (((.06, .06, .082), (.06, .06, .116)), 82., True),
    (((.06, .06, .0828), (.06, .06, .116)), 82.8, True),
    (((.044, .06, .082), (.076, .06, .082)), 81.7, True),
    (((.06, .06, .084), (.06, .06, .116)), 82., False)])
def test_a_port_ends_where_the_wire_meets_it_in_rfx(project, arm, stop_mm, touches):
    """The metal edges rfx solves at the port's upper node decide, not cell centres, which no thin wire holds."""
    from rfx.model.conductors import realized_conductors

    sim = _wire_dipole(arm)
    grid = sim._build_grid()
    i, j, k = grid.position_to_index((.06, .06, .082))
    metal = realized_conductors(sim, grid).pec_edges
    assert bool(metal[2][i, j, k] or metal[0][i, j, k] or metal[0][i - 1, j, k]) is touches
    port, = project(design_to_dict(sim)).common.ports
    assert (port.start[2], port.stop[2]) == pytest.approx((78., stop_mm))


@pytest.mark.parametrize("project", [plan_cst_projection, plan_hfss_projection])
def test_a_wire_beside_the_port_line_is_refused_with_its_own_reason(project):
    from rfx.interop import UnsupportedDesignFeature

    sim = _wire_dipole(((.0606, .06, .082), (.0606, .06, .116)))
    with pytest.raises(UnsupportedDesignFeature, match=r"metal edges of geometry\[1\] reach the node.*misses its declared surface"):
        project(design_to_dict(sim))
