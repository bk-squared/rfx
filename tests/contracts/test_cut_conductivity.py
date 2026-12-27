"""The bulk dielectric loss sees the same conformal metric as permittivity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

E0 = 8.8541878128e-12
C = 299792458.


@pytest.mark.parametrize("d", [3.,2.9,2.8,2.7,2.6])
@pytest.mark.parametrize("method", ["run", "forward"])
def test_uniform_static_relaxation(d, method):
    h = .001
    s = Simulation(domain=(.024,.024,d*h), dx=h, freq_max=12e9, snap="declared",
                   boundary=BoundarySpec(x="pec", y="pec", z=Boundary("pec","pec",conformal=True)))
    s.add_material("lossy", eps_r=4., sigma=.05)
    s.add(Box((0.,0.,0.), (.024,.024,.008)), material="lossy")
    p = (.012,.012,.002)
    s.add_source(p, "ez", amplitude_kind="current",
                 waveform=GaussianPulse(f0=4.e9, bandwidth=.5, amplitude=1.e-6))
    s.add_probe(p, "ez")
    dt = float(s.freeze_mesh().dt)
    v = np.asarray(getattr(s, method)(n_steps=4000).time_series, float)[:, 0]
    window = np.hanning(1000)
    ratio = abs(v[2000:3000] @ window) / abs(v[3000:] @ window)
    assert abs(np.log(ratio)/(1000*dt)*4*E0/.05 - 1) < .001


@pytest.mark.parametrize("d,h", [(6.2,.001), (6.4,.001), (6.4,.0005), (6.6,.001), (6.8,.001)])
def test_q_of_uniform_height_mode(d, h):
    with jax.enable_x64():
        _check_q(d, h)


def _check_q(d, h):
    f = C*np.sqrt(2.)/(2*.024*2)
    sigma = 2*np.pi*f*4*E0/40
    s = Simulation(domain=(.024,.024,14*h), dx=h, freq_max=8.e9,
                   boundary="pec", snap="declared", precision="float64")
    s.add_material("fill", eps_r=4., sigma=sigma)
    s.add(Box((0.,0.,0.),(.024,.024,(d+1)*h)), material="fill")
    s.add(Box((-2*h,-2*h,d*h),(.024+2*h,.024+2*h,15*h)), material="pec")
    p = (.012,.012,2*h)
    def drive(t):
        return jnp.where(t < 4.e-9, jnp.sin(np.pi*t/4.e-9)**4
                         * jnp.sin(2*np.pi*f*(t-2.e-9)), 0.)
    s.add_source(p, "ez", amplitude_kind="field", waveform=drive)
    s.add_probe(p, "ez")
    dt = float(s.freeze_mesh().dt)
    r = sigma*dt/(8*E0)
    delta = 2*(C*dt/h)**2*np.sin(np.pi*h/(2*.024))**2
    theta = np.arccos((1-delta/2)/np.sqrt(1-r*r))
    q = theta/(2*np.arctanh(r))
    n = round(3.e-9/dt)
    y = np.asarray(s.run(n_steps=4*n, conformal_pec=True).time_series, float)[:, 0]
    w = np.hanning(n)*np.exp(-1j*theta*np.arange(n))
    z = (w @ y[3*n:])/(w @ y[2*n:3*n])
    assert 0 < abs(z) < 1
    angle = theta + np.angle(z*np.exp(-1j*theta*n))/n
    measured = -n*angle/(2*np.log(abs(z)))
    assert abs(measured/q-1) < .001


def test_conductance_stamp_is_not_a_bulk_medium():
    from rfx.core.yee import MaterialArrays
    from rfx.grid import Grid
    from rfx.model.materials import with_components
    from rfx.model.tensor_operands import finish_conformal_materials

    grid = Grid(freq_max=8.e9, domain=(.008,)*3, dx=.001, cpml_layers=0)
    a = jnp.ones(grid.shape)
    m = MaterialArrays(eps_r=4*a, mu_r=a, sigma=5*a,
                       sigma_lumped=(3*a,None,None), sigma_film=(None,7*a,None))
    m = with_components(m, grid, periodic=(False,)*3)
    result = finish_conformal_materials(m, (a,)*3, (.25*a,.5*a,0*a))
    np.testing.assert_allclose([float(x[3,3,3]) for x in result.components.sigma_update],
                               [11.,11.,2.])
