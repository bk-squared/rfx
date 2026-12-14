"""Literal layout rows and independent numerical and refusal witnesses."""
from contextlib import contextmanager

import jax
import numpy as np
import pytest

from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.model import coax_planes as cp
from rfx.measurement.coax_records import coaxial_line_reflection_from_plane_voltages

SCENE = dict(inner_radius=1e-3, outer_radius=6e-3, eps_r=2.1, dz=1e-3, freq_max=4.5e9)
SMA = dict(inner_radius=.635e-3, outer_radius=2.055e-3, eps_r=2.1, dz=.25e-3, freq_max=18e9)
DEFAULT_ROWS = [
    ('scene', 1e-3, (33,4,17,17,17,6,105),157),
    ('scene', .5e-3, (65,8,32,34,34,12,204),313),
    ('scene', .25e-3, (129,16,63,68,68,24,402),625),
    ('sma', .25e-3, (49,4,18,26,26,9,133),300),
    ('sma', .125e-3, (98,8,35,51,51,17,259),599),
    ('sma', .0625e-3, (195,16,68,102,102,33,511),1198),
]
DECLARED_ROWS = [
    ('scene',1e-3,(25,4,10,11,11,6,91),157),
    ('scene',.5e-3,(49,8,19,21,21,12,175),313),
    ('scene',.25e-3,(97,16,37,41,41,24,343),625),
    ('sma',.25e-3,(55,4,23,31,31,9,144),300),
    ('sma',.125e-3,(110,8,45,62,62,17,282),599),
    ('sma',.0625e-3,(219,16,89,124,124,33,557),1198),
]
PIN = dict(SCENE, dz=.5e-3, freq_min=1.5e9, kappa=1.09, tolerance=1e-3)
CB_PIN = dict(SMA, dz=.0625e-3, kappa=.27)


@contextmanager
def _raises_exact(kind, *, match):
    """A later subclass refusal cannot stand in for the required refusal."""
    with pytest.raises(kind, match=match) as caught:
        yield caught
    assert type(caught.value) is kind


@pytest.fixture(autouse=True)
def clear_cache():
    cp._coax_plane_rule.cache_clear()
    yield
    cp._coax_plane_rule.cache_clear()


@pytest.mark.parametrize('line,dz,expected,bound', DEFAULT_ROWS)
def test_default_band_rows(line, dz, expected, bound):
    rule = cp.coax_plane_rule(**dict(SCENE if line == 'scene' else SMA, dz=dz))
    assert rule[:7] == expected
    assert rule.search_bound == bound
    assert (rule.start_fallback, rule.clearance_fallback) == (False, False)


@pytest.mark.parametrize('line,dz,expected,bound', DECLARED_ROWS)
def test_declared_band_rows(line, dz, expected, bound):
    rule = cp.coax_plane_rule(**dict(SCENE if line == 'scene' else SMA, dz=dz,
        freq_min=1.5e9 if line == 'scene' else 1e9))
    assert rule[:7] == expected
    assert rule.search_bound == bound
    assert (rule.start_fallback, rule.clearance_fallback) == (False, False)


def test_start_fallback_pin():
    rule = cp.coax_plane_rule(**PIN)
    assert rule[:7] == (56,16,24,27,27,12,276)
    assert (rule.start_fallback, rule.clearance_fallback) == (True, False)


def test_clearance_fallback_row():
    rule = cp.coax_plane_rule(**CB_PIN)
    assert rule[:7] == (219,8,89,118,118,33,463)
    assert (rule.start_fallback, rule.clearance_fallback) == (False, True)


@pytest.mark.parametrize('args,kc1,kc2,fc', [(SCENE,290.42,507.43,9562164522.670092), (SMA,764.41,1440.12,25168563662.759033)])
def test_cutoff_wavenumbers(args, kc1, kc2, fc):
    rule = cp.coax_plane_rule(**args)
    assert rule.cutoff_wavenumber_te11 == pytest.approx(kc1, abs=.01)
    assert rule.cutoff_wavenumber_te21 == pytest.approx(kc2, abs=.01)
    assert rule.cutoff_frequency_te11 == pytest.approx(fc, rel=1e-12)


def test_eps_r_scaling():
    rule = cp.coax_plane_rule(**dict(SCENE, eps_r=8.4, freq_max=2.25e9))
    assert rule[:9] == (33,4,17,17,17,6,105,False,False)
    assert rule.cutoff_frequency_te11 == pytest.approx(4781082261.335046, rel=1e-12)


@pytest.mark.parametrize('args,counts', [(SCENE,(1,1)), (PIN,(11,1)), (CB_PIN,(1,13))])
def test_all_bin_evaluation_counts(monkeypatch, args, counts):
    seen = [0,0]
    for index, name in enumerate(('_start_error','_source_error')):
        original = getattr(cp,name)
        def wrapped(z,beta,*rest,_index=index,_original=original):
            seen[_index] += len(beta) == 41
            return _original(z,beta,*rest)
        monkeypatch.setattr(cp,name,wrapped)
    cp.coax_plane_rule(**args)
    assert tuple(seen) == counts


@pytest.mark.parametrize('args,n', [(SCENE,33),(PIN,55)])
def test_one_bin_error_is_bin_zero(args,n):
    i = cp._line_inputs(args['inner_radius'],args['outer_radius'],args['eps_r'],args['dz'],args['freq_max'],args.get('freq_min',args['freq_max']/10),args.get('kappa',.54))
    one,every = cp._start_errors(i)
    assert abs(one(n)-every(n)[0]) <= 1e-9


@pytest.mark.parametrize('higher_modes',[False,True])
def test_fit_matches_public_fit(higher_modes):
    z = 1e-3*(10+4*np.arange(12))
    load = .3*np.exp(.7j)
    v = np.exp(120j*z)+load*np.exp(-120j*z)
    if higher_modes:
        v += np.exp(1.1j)*np.exp(-250*z)+np.exp(2.3j)*np.exp(-.9313*480*z)
    actual = cp._fit_reflection(z,v[None,:])[0]
    public = coaxial_line_reflection_from_plane_voltages(z,v,reference_plane_m=0).reflection
    assert abs(actual-public) <= 1e-9
    if not higher_modes:
        assert abs(actual-load) <= 1e-9


@pytest.mark.parametrize('name,value',[('eps_r',2.1),('freq_min',1.5e9)])
def test_refuses_traced_input(name,value):
    with _raises_exact(RfxRefusal,match=name+' must be a concrete real number'):
        jax.jit(lambda e: cp.coax_plane_rule(**dict(SCENE,**{name:e})))(value)


@pytest.mark.parametrize('name',['inner_radius','outer_radius','eps_r','dz','freq_max','kappa'])
@pytest.mark.parametrize('value',[0.,-1.,np.nan,np.inf])
def test_refuses_nonpositive_inputs(name,value):
    with _raises_exact(RfxRefusal,match=name+' must be a finite positive number'):
        cp.coax_plane_rule(**dict(SCENE,**{name:value}))


def test_refuses_outer_not_above_inner():
    with _raises_exact(RfxRefusal,match='outer_radius must exceed inner_radius.*6 mm'):
        cp.coax_plane_rule(**dict(SCENE,inner_radius=6e-3))


@pytest.mark.parametrize('value',[0.,-1.,4.5e9,9e9,np.nan])
def test_refuses_freq_min_outside_band(value):
    with _raises_exact(RfxRefusal,match='freq_min must satisfy.*4.5e\\+09 Hz') as caught:
        cp.coax_plane_rule(**dict(SCENE,freq_min=value))
    assert f'{value:.6g}' in str(caught.value)


@pytest.mark.parametrize('value',[0.,1.,-.1,1.5,np.nan])
def test_refuses_tolerance_outside_unit_interval(value):
    with _raises_exact(RfxRefusal,match='tolerance must satisfy') as caught:
        cp.coax_plane_rule(**dict(SCENE,tolerance=value))
    assert repr(value) in str(caught.value)


def test_refuses_radius_ratio():
    with _raises_exact(RfxUnsupported,match='ratio 200.*100'):
        cp.coax_plane_rule(**dict(SCENE,inner_radius=1e-4,outer_radius=2e-2))


def test_refuses_freq_max_at_cutoff():
    with _raises_exact(RfxUnsupported,match='10 GHz.*9.56216 GHz'):
        cp.coax_plane_rule(**dict(SCENE,freq_max=10e9,freq_min=1e9))


def test_refuses_phase_step_at_pi():
    with _raises_exact(RfxRefusal,match='at or above pi'):
        cp.coax_plane_rule(**dict(SCENE,kappa=4.))


@pytest.mark.parametrize('name,message', [('_start_error','no first-plane offset up to 157 cells.*0.008'),('_source_error','no source clearance up to 157 cells.*0.001')])
def test_refuses_search_bound(monkeypatch,name,message):
    monkeypatch.setattr(cp,name,lambda z,beta,*rest:np.ones(len(beta)))
    with _raises_exact(RfxUnsupported,match=message):
        cp.coax_plane_rule(**SCENE)


def test_refuses_closed_form_clearance_bound(monkeypatch):
    monkeypatch.setattr(cp,'CLEARANCE_SCAN_FACTOR',0)
    with _raises_exact(RfxUnsupported,match='scan bound of 0 cells'):
        cp.coax_plane_rule(**SCENE)


def test_refuses_cutoff_scan_without_root(monkeypatch):
    monkeypatch.setattr(cp, 'CUTOFF_SCAN', (.01,.02,1e-3))
    with _raises_exact(RfxUnsupported,match='holds no TE11 root.*ratio 6'):
        cp.coax_plane_rule(**SCENE)


def test_refuses_zero_spacing():
    with _raises_exact(RfxRefusal,match='kappa 1e-15.*plane spacing of 0 cells'):
        cp.coax_plane_rule(**dict(SCENE,kappa=1e-15))


@pytest.mark.parametrize('name,search',[('_start_error','first-plane offset'),('_source_error','source clearance')])
def test_refuses_nonfinite_fit_error(monkeypatch,name,search):
    monkeypatch.setattr(cp,name,lambda z,beta,*rest:np.full(len(beta),np.nan))
    with _raises_exact(RfxUnsupported,match='is not finite.*'+search):
        cp.coax_plane_rule(**SCENE)
