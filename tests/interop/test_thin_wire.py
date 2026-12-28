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
