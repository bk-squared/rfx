"""Magnetic contact against an exact height-independent cavity mode."""

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

C = 299792458.


def filled(d, er, *, domain_wall=False, over=0., h=.001, smoothing=False):
    p = round(.024/h)
    top = d*h
    bc = BoundarySpec(x="pec", y="pec", z=Boundary("pec", "pec", conformal=domain_wall))
    s = Simulation(domain=(.024,.024,top if domain_wall else (int(d)+7)*h),
                   dx=h, boundary=bc, freq_max=8e9, snap="strict" if d > 40 else "declared")
    s.add_material("fill", mu_r=er)
    s.add(Box((0.,0.,0.), (.024,.024,top+over*h)), material="fill")
    if not domain_wall:
        s.add(Box((-2*h,-2*h,top), (.024+2*h,.024+2*h,(int(d)+8)*h)), material="pec")
    dt = float(s.freeze_mesh().dt)
    arg = np.sqrt(2/er)*(C*dt/h)*np.sin(np.pi/(2*p))
    exact = np.arcsin(arg)/(np.pi*dt)
    s.add_source((.012,.012,2*h), "ez", amplitude_kind="current",
                 waveform=GaussianPulse(f0=exact, bandwidth=.22, amplitude=1.e-6))
    s.add_probe((.012,.012,2*h), "ez")
    r = s.run(n_steps=12000, conformal_pec=True, subpixel_smoothing=smoothing)
    y = np.asarray(r.time_series, float)[:, 0]
    return y, dt, exact


@pytest.mark.parametrize("d,er", [(6.2,4.), (6.4,4.), (6.6,4.)])
@pytest.mark.parametrize("domain_wall", [False, True])
def test_magnetic_contact_supports_the_filled_mode(d, er, domain_wall):
    y, dt, exact = filled(d, er, domain_wall=domain_wall)
    assert np.isfinite(y).all()
    for stop in (9000,10500,12000):
        v = y[3000:stop]
        v = (v-v.mean())*np.hanning(v.size)
        t = dt*np.arange(v.size)
        def amplitude(f):
            return abs(v @ np.exp(-2j*np.pi*f*t))
        fs = exact*np.linspace(.95,1.30,141)
        a = np.array([amplitude(f) for f in fs])
        i = int(a.argmax())
        assert 0 < i < len(fs)-1 and a[i] > 0.
        lo, hi = fs[i-1], fs[i+1]
        for _ in range(14):
            x, z = (2*lo+hi)/3, (lo+2*hi)/3
            if amplitude(x) < amplitude(z):
                lo = x
            else:
                hi = z
        assert abs((lo+hi)/(2*exact)-1) < .001
