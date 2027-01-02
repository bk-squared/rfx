"""Section refusals and the explicit V/I reader on unsupported feeds."""

import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.geometry.csg import Box
from rfx.measurement.msl_section_reference import require_section_boundaries
from tests.unit.sparams.test_msl_section_directions import _capture


def _line(boundary):
    sim = Simulation(freq_max=5e9, domain=(.01, .006, .003), dx=.00025,
                     boundary=boundary, cpml_layers=4, snap="declared")
    sim.add_material('substrate', eps_r=2.2)
    sim.add(Box((0, 0, 0), (.01, .006, .0005)), material='substrate')
    sim.add(Box((0, .0025, .0005), (.01, .0035, .0005)), material='pec')
    sim.add_msl_port((.002, .003, 0), width=.001, height=.0005,
                     n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    return sim


def _check_vi_reader(sim, code):
    result = sim.compute_msl_s_matrix(n_steps=32, freqs=np.array([1e9]))
    assert result.wave_reader == 'voltage_current'
    assert code in result.wave_reader_reason
    assert np.isfinite(result.S).all()


@pytest.mark.parametrize('calculator', ['compute_msl_s_matrix', 'compute_mixed_s_matrix'])
@pytest.mark.parametrize('kind', ['transverse_pmc', 'transverse_periodic', 'conformal'])
def test_boundary_operator_section_refusal(calculator, kind):
    boundaries = dict(transverse_pmc=BoundarySpec(x='cpml', y='pmc', z=Boundary(lo='pec', hi='cpml')),
        transverse_periodic=BoundarySpec(x='cpml', y='periodic', z=Boundary(lo='pec', hi='cpml')),
        conformal=BoundarySpec(x='cpml', y=Boundary(lo='pec', hi='pec', conformal=True),
                              z=Boundary(lo='pec', hi='cpml')))
    sim = _line(boundaries[kind])
    if calculator == 'compute_mixed_s_matrix':
        sim.add_port((.008, .003, .00025), impedance=50)
    code = 'msl_section_' + kind
    with pytest.raises(RfxUnsupported, match=code) as caught:
        require_section_boundaries(sim)
    assert 'raw run()/forward()' in str(caught.value)
    if calculator == 'compute_msl_s_matrix':
        _check_vi_reader(sim, code)


@pytest.mark.parametrize('kind', ['wall_loss', 'rlc'])
def test_feed_operator_section_refusal(kind):
    sim = _line('pec')
    if kind == 'wall_loss':
        sim.add_wall_loss(sigma_bulk=5.8e7, f0=1e9, faces='z_lo')
    else:
        sim.add_lumped_rlc((.00275, .003, .00025), component='ex', L=1e-9,
                           topology='parallel')
    code = 'msl_section_' + kind + '_feed'
    with pytest.raises(RfxUnsupported, match=code) as caught:
        _capture(sim)
    assert 'off the line at the first probe' in str(caught.value)
    assert 'raw run()/forward()' in str(caught.value)
    _check_vi_reader(sim, code)


@pytest.mark.parametrize('kind', ['parallel', 'split', 'series', 'single'])
def test_rc_feed_at_public_entry(kind, monkeypatch):
    from rfx.core.yee import EPS_0
    from rfx.measurement._msl_section_model import _CAPTURE
    from rfx.stepping import prepared

    class SectionPrepared(Exception):
        pass

    def check_section(*args, **kwargs):
        section, = _CAPTURE.get().sections
        np.testing.assert_allclose([section.eps[0, 6, 4], section.sigma[0, 6, 4]], [2., 1.])
        raise SectionPrepared

    sim = _line('pec')
    for x in ((.00275,) if kind == 'single' else (.002, .00225, .0025, .00275)):
        pos = (x, .0015, .001)
        if kind == 'split':
            sim.add_lumped_rlc(pos, component='ex', R=4000., topology='parallel')
            sim.add_lumped_rlc(pos, component='ex', C=EPS_0 * .00025, topology='parallel')
        else:
            sim.add_lumped_rlc(pos, component='ex', R=4000., C=EPS_0 * .00025,
                               topology='series' if kind == 'series' else 'parallel')
    if kind == 'single':
        return _check_vi_reader(sim, 'msl_section_rlc_feed')
    refusal = 'msl_section_rlc_feed' if kind == 'series' else None
    with monkeypatch.context() as patch:
        patch.setattr(prepared, 'advance', check_section)
        with pytest.raises(RfxUnsupported if refusal else SectionPrepared, match=refusal):
            _capture(sim)
    with pytest.raises(RfxRefusal, match='add_lumped_rlc'):
        sim.compute_msl_s_matrix(n_steps=1, freqs=np.array([1e9]))


@pytest.mark.parametrize('kind', ['dispersive', 'kerr', 'f0_sheet'])
def test_b2_feed_material_section_refusal(kind):
    from rfx import DebyePole
    sim = _line('pec')
    name = 'msl_section_' + kind + '_feed'
    if kind == 'f0_sheet':
        sim.add_thin_conductor(Box((0, .001, .00075), (.01, .002, .00075)),
                               sigma_bulk=5.8e7, surface_impedance_f0=1e9)
    else:
        properties = dict(eps_r=2.2)
        if kind == 'dispersive':
            properties['debye_poles'] = [DebyePole(delta_eps=1., tau=1e-11)]
        elif kind == 'kerr':
            properties['chi3'] = 1e-18
        sim.add_material('feed_test', **properties)
        sim.add(Box((0, 0, 0), (.01, .006, .0005)), material='feed_test')
    with pytest.raises(RfxUnsupported, match=name):
        _capture(sim)
    _check_vi_reader(sim, name)


@pytest.mark.parametrize('kind', ['debye', 'lorentz'])
def test_mixed_dispersive_feed_section_refusal(kind):
    from rfx import DebyePole, LorentzPole
    sim = _line('pec')
    properties = (dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)]) if kind == 'debye'
                  else dict(lorentz_poles=[LorentzPole(omega_0=2 * np.pi * 10e9,
                       delta=1e9, kappa=(2 * np.pi * 2e9)**2)]))
    sim.add_material('pole_feed', eps_r=2.2, **properties)
    sim.add(Box((0, 0, 0), (.01, .006, .0005)), material='pole_feed')
    sim.add_port((.008, .003, .00025), component='ez', impedance=50.)
    with pytest.raises(RfxUnsupported, match='msl_section_dispersive_feed'):
        _capture(sim)


def test_strip_beside_a_magnetic_wall_keeps_voltage_and_current():
    """The wall mirrors the feed, and the image is a second conductor."""
    sim = _line(BoundarySpec(x='cpml', y=Boundary(lo='pmc', hi='cpml'), z=Boundary(lo='pec', hi='cpml')))
    _check_vi_reader(sim, 'msl_section_transverse_pmc')
