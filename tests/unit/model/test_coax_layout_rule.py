"""Layout admission for material primals, declared bins and calculator overrides."""
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.measurement.coax_port import refuse_bins_outside_band
from rfx.sparams._coax_calculator_layout import calculator_end, reflection_layout, two_port_layout
from tests.contracts.test_cause_c20_coax_layout import scene


def test_material_scalar_primal_is_grad_safe():
    sim=scene()
    grid=sim._build_grid()
    def resolved(scale):
        end=calculator_end(grid,sim._coaxial_ports[0],face='top',cap=grid.shape[2]-grid.pad_z_hi-2,
            reference=grid.pad_z_lo+4,freq_max=4.5e9,layout_tolerance=1e-2,eps_scale=scale)
        assert end.rule.min_line_cells==91
        return scale*2
    assert jax.grad(resolved)(1.)==2.
    with pytest.raises(RfxUnsupported,match='eps_scale under jax.jit'):
        jax.jit(resolved)(1.)
    with pytest.raises(RfxUnsupported,match='eps_scale under jax.vmap'):
        jax.vmap(resolved)(jnp.array([1.,1.]))


def test_two_port_uniform_end_sections_allow_central_dut():
    sim=scene(length=.4)
    grid=sim._build_grid()
    values=np.ones(grid.shape)
    middle=grid.pad_z_lo+200
    values[:,:,middle:middle+2]=1.1
    top,bottom=two_port_layout(grid,sim._coaxial_ports[0],4.5e9,layout_tolerance=1e-2,eps_scale=values)
    assert top.rule.min_line_cells==bottom.rule.min_line_cells==91
    values[:,:,top.source:top.source+1]=1.1
    with pytest.raises(RfxUnsupported,match='spatially non-uniform.*eps_scale'):
        two_port_layout(grid,sim._coaxial_ports[0],4.5e9,layout_tolerance=1e-2,eps_scale=values)


def test_reflection_refuses_nonuniform_permittivity():
    sim=scene()
    grid=sim._build_grid()
    scale=np.ones(grid.shape)
    scale[:,:,grid.pad_z_lo+20]=1.2
    with pytest.raises(RfxUnsupported,match='spatially non-uniform.*eps_scale'):
        reflection_layout(grid,sim._coaxial_ports[0],4.5e9,dut_offset_cells=4,layout_tolerance=1e-2,
            probe_count=None,probe_start_cells=None,probe_spacing_cells=None,eps_scale=scale)


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize("freq_min", [None, 1.5e9])
def test_requested_bins_closed_dtype_endpoints(dtype, freq_min):
    low = dtype(450e6 if freq_min is None else freq_min)
    high = dtype(4.5e9)
    refuse_bins_outside_band(np.array([low, high]), freq_min, 4.5e9)
    with pytest.raises(RfxRefusal, match='freq_min='):
        refuse_bins_outside_band(np.array([np.nextafter(low, dtype(-np.inf))]), freq_min, 4.5e9)
    with pytest.raises(RfxRefusal, match='freq_max='):
        refuse_bins_outside_band(np.array([np.nextafter(high, dtype(np.inf))]), freq_min, 4.5e9)


def test_spacing_override_recomputes_full_rule():
    sim=scene(dz=.5e-3)
    grid=sim._build_grid()
    end=calculator_end(grid,sim._coaxial_ports[0],face='top',cap=grid.shape[2]-grid.pad_z_hi-2,
        reference=grid.pad_z_lo+4,freq_max=4.5e9,layout_tolerance=1e-2,probe_spacing_cells=16)
    assert end.rule.spacing_cells==16
    assert end.rule.start_cells!=49
    with pytest.raises(RfxRefusal,match='at most 45.*at or above pi'):
        calculator_end(grid,sim._coaxial_ports[0],face='top',cap=grid.shape[2]-grid.pad_z_hi-2,
            reference=grid.pad_z_lo+4,freq_max=4.5e9,layout_tolerance=1e-2,probe_spacing_cells=46)


def test_nonuniform_z_refused():
    sim=scene()
    grid=sim._build_grid()
    proxy=SimpleNamespace(**grid.__dict__)
    proxy.is_constant=lambda axis:False
    with pytest.raises(RfxUnsupported,match='non-uniform z cells'):
        calculator_end(proxy,sim._coaxial_ports[0],face='top',cap=1000,opposite=0,
            freq_max=4.5e9,layout_tolerance=1e-2)


def test_calculator_tolerance_selects_pinned_budget():
    sim=scene(dz=.5e-3)
    sim._coaxial_ports[0]=sim._coaxial_ports[0]._replace(layout_tolerance=1e-3)
    grid=sim._build_grid()
    _,end=reflection_layout(grid,sim._coaxial_ports[0],4.5e9,dut_offset_cells=4,layout_tolerance=1e-3,
        probe_count=None,probe_start_cells=None,probe_spacing_cells=None,eps_scale=None)
    assert end.rule.min_line_cells==276
    assert end.rule[:7]==(56,16,24,27,27,12,276)
