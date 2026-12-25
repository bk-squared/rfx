"""Full-aperture PEC cavity, 12 x 12 x 6.6 mm, with a fixed 0.6 mm row.

The bottom 3 mm have relative permittivity 10. The next row has diagonal
epsilon (2.5, 2.5, 1.6) and optionally conductivity (1.6, 1.6, 0.64) S/m.
The top 3 mm are air. Refine x, y and both outer regions in z together.
Outer z cells taper from 105% to 95% of the mean pitch toward the layer.

Drive the bottom face of the row with a sine-weighted current sheet from
0 to 1.5 ns. TE_z(1,0) uses Ey sin(pi x/a) uniform in y and reads its
projection on that face and Ez at (a/4, b/4, 3 mm). TM_z(1,1) uses Ez sin(pi x/a) sin(pi y/b) and
reads the central Ez edge in the row. Identify the strongest free pole
within 20% of the lowest continuous root on [1.5, 3.1] ns. Compare decay
on [1.5, 2.1] ns. The gradient reads 8.85 GHz over 9, 13.5 and 18 ns.
Its seventh leaf is the bottom region's epsilon, traced into all three
components around the fixed row, as a user composes an isotropic override.

For the laminate diagnostic only, the bottom fraction of the row has
epsilon 4 and the remainder is air. The scalar model uses its arithmetic
mean. The diagonal model uses the harmonic mean in z.
"""
from functools import partial
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq, root

from rfx import CellComponents, Simulation, ringdown
from rfx.harminv import matrix_pencil
from rfx.measurement.ringdown_tail import completion_tail, plain_dft

pytestmark = pytest.mark.slow
A, L, H = .012, .003, .0006
OFF, INTERVAL = 1.5e-9, .6e-9
LOSS = (1.6, 1.6, .64)
BIN = 8.85e9
MESHES = (16, 20, 24)


def reference(te, *, loss=False, normal=1.6, fraction=None):
    """Transfer (Ey, Ey') or (Ht, Ht'/epsilon_t) with exp(+i omega t)."""
    def residual(f):
        w = 2*np.pi*f
        kt2 = (np.pi/A)**2 * (1 if te else 2)
        layer = [(2.5, normal, H)]
        if loss:
            scale = 1j/(8.8541878128e-12*w)
            layer = [(2.5 - LOSS[0]*scale, normal - LOSS[2]*scale, H)]
        if fraction is not None:
            layer = [(4., 4., H*fraction), (1., 1., H*(1-fraction))]
        v, u = (0., 1.) if te else (1., 0.)
        for et, ez, d in [(10., 10., L), *layer, (1., 1., L)]:
            b = 1 if te else et
            k2 = et*((w/299792458.)**2 - kt2/(et if te else ez))
            k = np.sqrt(complex(k2))
            c, s = np.cos(k*d), d*np.sinc(k*d/np.pi)
            v, u = c*v + b*s*u, c*u - k2*s*v/b
        return v if te else u

    if not loss:
        return brentq(lambda f: residual(f).real, 6e9, 12e9)

    def equations(pair):
        value = residual(complex(*pair)*1e9)
        return value.real, value.imag

    result = root(equations, (reference(te)/1e9, .3))
    assert result.success and result.x[1] > 0
    return complex(*result.x)*1e9


def cavity(n, te, duration=3.1e-9):
    dx = A/n
    m = n//4
    outer = (L/m)*np.linspace(1.05, .95, m)
    widths = np.r_[outer, H, outer[::-1]]
    sim = Simulation(domain=(A, A, 2*L+H), dx=dx, boundary="pec", freq_max=15e9,
                     dx_profile=np.full(n, dx), dy_profile=np.full(n, dx),
                     dz_profile=widths, precision="float64")
    grid = sim._build_realized_grid()
    assert grid.shape == (n+1, n+1, 2*m+2)
    for axis, expected in enumerate((np.full(n, dx), np.full(n, dx), widths)):
        np.testing.assert_allclose(grid.cells(axis)[:len(expected)], expected, rtol=1e-7)
    dt = float(grid.dt)
    steps = int(np.ceil(duration/dt))
    carrier = 10.6e9 if te else 8.75e9
    weights = []
    for i in range(1, n):
        for j in range(0 if te else 1, n):
            pos = (i*dx, j*dx, L)
            weight = np.sin(np.pi*i/n)*(1 if te else np.sin(np.pi*j/n))

            def pulse(t, weight=weight):
                x = t - OFF/2
                return jnp.where(t < OFF, weight*1e-10*jnp.sin(2*np.pi*carrier*x)
                                 * jnp.exp(-(x/.16e-9)**2), 0.)

            sim.add_source(pos, "ey" if te else "ez", waveform=pulse, amplitude_kind="current")
            if te:
                sim.add_probe(pos, "ey")
                weights.append(weight)
    probe = A/4 if te else A/2
    sim.add_probe((probe, probe, L), "ez")
    row = jnp.arange(grid.shape[2]) == m
    below = jnp.arange(grid.shape[2]) < m

    def field(value, base):
        return jnp.broadcast_to(jnp.where(row, value, base), grid.shape)

    @partial(jax.jit, static_argnames=("scalar",))
    def record(values, scalar=False):
        background = jnp.where(below, values[6] if values.shape[0] > 6 else 10., 1.)
        eps = CellComponents(*(field(v, background) for v in values[:3]))
        sigma = CellComponents(*(field(v, 0.) for v in values[3:6]))
        data = sim.forward(eps_override=eps.x if scalar else eps, sigma_override=None if scalar else sigma,
                           n_steps=steps, checkpoint=False, skip_preflight=True).time_series
        if te:
            return data[:, :-1] @ jnp.asarray(weights), data[:, -1]
        return data[:, 0], None

    return dt, record


def pole(record, dt, ref):
    trace, ez = record
    if ez is not None:
        np.testing.assert_array_equal(ez, 0.)
    free = np.asarray(trace)[int(np.ceil(OFF/dt)):]
    modes = matrix_pencil(free, dt, .8*ref.real, 1.2*ref.real, sv_threshold=1e-6)
    return max((p for p in modes if .8*ref.real < p.freq < 1.2*ref.real),
               key=lambda p: p.amplitude)


@pytest.mark.parametrize("n", MESHES)
@pytest.mark.parametrize("te", [True, False], ids=["TE", "TM"])
def test_uniaxial_layer(n, te):
    with jax.enable_x64():
        dt, solve = cavity(n, te)
        eps = (2.5, 2.5, 1.6)
        zero = (0., 0., 0.)
        baseline = solve(jnp.array((*eps, *zero)))
        exact = reference(te)
        free = pole(baseline, dt, exact)
        changed = solve(jnp.array((2.5, 2.5, 2.5, *zero)))
        perturbed = pole(changed, dt, reference(te, normal=2.5))
        if te:
            z_loss = solve(jnp.array((*eps, 0., 0., LOSS[2])))
            for trace, ez in (changed, z_loss):
                np.testing.assert_array_equal(ez, 0.)
                np.testing.assert_array_equal(np.asarray(trace).view(np.uint8),
                                              np.asarray(baseline[0]).view(np.uint8))
        else:
            assert perturbed.freq < free.freq
        ref = reference(te, loss=True)
        measured = pole(solve(jnp.array((*eps, *LOSS))), dt, ref)
        alpha = 2*np.pi*ref.imag
        decay_db = 20/np.log(10)*INTERVAL
        print("layer", n, te, dt, exact, free.freq, perturbed.freq, ref,
              measured.freq, alpha, measured.decay, file=sys.stderr)
        assert abs(free.freq/exact - 1) <= .01
        assert abs(measured.freq/ref.real - 1) <= .01
        assert abs(measured.freq - ref.real) <= .1*(2*ref.imag)
        assert alpha*decay_db >= 6 and measured.decay > 0
        assert abs(measured.decay - alpha)*decay_db <= 2
        for f in (.3, .5, .8):
            ref = reference(te, fraction=f)
            tangent = 1+3*f
            normal = 1/(1-f+f/4)
            values = jnp.array((tangent, tangent, normal, *zero))
            diagonal = pole(solve(values), dt, ref)
            isotropic = pole(solve(values, scalar=True), dt, ref)
            print("laminate", n, te, f, ref, diagonal.freq, isotropic.freq, file=sys.stderr)


def check_tail(series, dt):
    n = len(series)
    assert n//4*dt > OFF
    bins = np.array([BIN])
    samples = np.asarray(series)[:, None]
    model = ringdown.identify(samples, dt, n//2, n, freq_max=15e9)
    plain = plain_dft(samples, dt, bins)
    tail = completion_tail(model, n-1, bins)
    indicator = ringdown.early_start_witness(
        samples, dt, bins, n, .5, freq_max=15e9, plain=plain, spectra=plain+tail,
        observable=lambda value: value/np.abs(plain))
    ratio = float(np.max(np.abs(tail/plain)))
    print("tail", n, ratio, indicator.value, file=sys.stderr)
    assert indicator.value <= ringdown.RingdownSpec().witness_tol
    assert ratio <= .01


@pytest.mark.parametrize("mesh", MESHES)
def test_tm_layer_gradient(mesh):
    """Vary each row value and the bottom epsilon alone with the others fixed."""
    ref = reference(False, loss=True)
    assert abs(BIN-ref.real) < ref.imag
    with jax.enable_x64():
        dt, solve = cavity(mesh, False, duration=18e-9)
        params = jnp.array((2.5, 2.5, 1.6, *LOSS, 10.))
        lengths = [int(np.ceil(t/dt)) for t in (9e-9, 13.5e-9, 18e-9)]
        baseline, _ = solve(params)
        for n in lengths:
            check_tail(baseline[:n], dt)

        def magnitudes(values):
            trace, _ = solve(values)
            phasor = jnp.exp(-2j*np.pi*BIN*dt*jnp.arange(len(trace)))
            return dt*jnp.stack([jnp.abs(jnp.sum(trace[:n]*phasor[:n])) for n in lengths])

        for i, direction in enumerate(jnp.eye(7)):
            _, ad = jax.jvp(magnitudes, (params,), (direction,))
            h = 1e-4
            fd = (magnitudes(params+h*direction)-magnitudes(params-h*direction))/(2*h)
            print("gradient", mesh, i, np.asarray(ad).tolist(), np.asarray(fd).tolist(), file=sys.stderr)
            assert np.all(np.abs(fd) > 0)
            np.testing.assert_allclose(ad, fd, rtol=1e-3, atol=0)
            np.testing.assert_allclose(ad[1:], ad[0], rtol=1e-2, atol=0)
