"""What a user reads from one run, on one GPU against two: records, S, planes, flux, far field, gradient.

S, planes, flux, far field and gradient keep 1e-4 of their peak. Probe records keep 9 ULP of the peak on
a uniform mesh. On a graded mesh with a Debye block and an absorber the compiled steps round in another
order from bit-equal operands, and the difference follows the running sum of the field: at step n it may
reach ROUNDING x that sum. On two CPU devices it is 1.8 to 2.0 times 1.2e-7 x the sum, where one float32
run is 4.6 to 6.2 times it away from float64; it does not grow after the pulse (400, 800, 1600 steps).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation
from rfx.farfield import directivity, radiation_pattern
from rfx.measurement.farfield import compute_far_field
from rfx.sources.sources import GaussianPulse
from tests.contracts.path_equivalence.comparison import array_peak, compare

pytestmark = pytest.mark.multi_gpu
FREQS = np.array([4e9, 7e9, 10e9])
STEPS = 400
ROUNDING = 4 * 1.2e-7
WIDTHS = np.r_[[1.] * 6, np.linspace(.9, 1.1, 12), [1.] * 6] * 1e-3
CENTRE = float(np.sum(WIDTHS[:12]))


def model(port, graded):
    sim = Simulation(freq_max=12e9, domain=(float(np.sum(WIDTHS)), .018, .018), dx=1e-3, boundary='cpml',
                     cpml_layers=5, precision='float32', **({'dx_profile': WIDTHS} if graded else {}))
    sim.add_material('block', eps_r=2.5, debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
    sim.add(Box((CENTRE - 3e-3, .006, .006), (CENTRE + 4e-3, .012, .009)), material='block')
    sim.add_port((CENTRE, .009, .010), 'ez', impedance=50., waveform=GaussianPulse(f0=7e9, bandwidth=.8),
                 **({'extent': 2e-3} if port == 'wire' else {}))
    sim.add_probe((CENTRE + 5e-3, .010, .011), 'ez')
    sim.add_probe((CENTRE - 6e-3, .008, .008), 'ez')
    sim.add_probe((CENTRE - 5e-3, .008, .007), 'hy')
    return sim


def observed(port, graded):
    sim = model(port, graded)
    sim.add_dft_plane_probe(axis='z', coordinate=.013, component='ez', freqs=FREQS, name='plane')
    sim.add_flux_monitor(axis='x', coordinate=CENTRE + 7e-3, freqs=FREQS, name='flux')
    sim.add_ntff_box((2e-3, 2e-3, 2e-3), (CENTRE * 2 - 2e-3, .016, .016), freqs=FREQS)
    return sim


def results(result):
    from rfx.probes.probes import flux_spectrum
    theta, phi = np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 37)
    far = compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi)
    field = array_peak(far.E_theta, far.E_phi)
    return {'S': (result.s_params, None), 'plane': (result.dft_planes['plane'].accumulator, None),
            'flux': (flux_spectrum(result.flux_monitors['flux']), None),
            'E_theta': (far.E_theta, field), 'E_phi': (far.E_phi, field),
            'directivity': (10 ** (np.asarray(directivity(far)) / 10), None),
            'pattern': (10 ** (np.asarray(radiation_pattern(far)) / 10), None)}


def check_results(devices, port, graded, record_property=lambda *_: None):
    measured = []
    with jax.default_device(devices[0]):
        one = observed(port, graded).run(n_steps=STEPS, compute_s_params=True, s_param_freqs=FREQS, skip_preflight=True)
    several = observed(port, graded).run(n_steps=STEPS, compute_s_params=True, s_param_freqs=FREQS,
                                         skip_preflight=True, devices=devices)
    assert np.all(np.any(one.time_series, axis=0))
    assert len(several.time_series.devices()) == len(devices)
    law = []
    try:
        for family, columns in (('E probes', slice(0, 2)), ('H probe', slice(2, 3))):
            expected, actual = (np.asarray(r.time_series, np.float64)[:, columns] for r in (one, several))
            if graded:
                allowed = ROUNDING * np.cumsum(np.abs(expected).max(axis=1))
                difference = np.abs(actual - expected).max(axis=1)
                ratio = float(np.max(np.divide(difference, allowed, out=np.where(difference > 0, np.inf, 0.),
                                               where=allowed > 0)))
                law.append((family, ratio, 1.))
                assert ratio <= 1., (family, 'accumulated rounding', ratio)
            else:
                compare(expected, actual, record=family, kind='step', measurements=measured)
        expected, actual = results(one), results(several)
        for name, (value, peak) in expected.items():
            assert np.any(value), name
            compare(value, actual[name][0], record=name, kind='accumulated', measurements=measured, peak=peak)
    finally:
        record_property('measurements', law + [(m['record'], m['relative'], m['relative_bar']) for m in measured])


def check_gradient(devices, record_property=lambda *_: None):
    """Reverse mode through a permittivity override on every cell of the graded grid."""
    sim = model('lumped', True)
    shape = sim._build_nonuniform_grid().shape
    design = jnp.ones(shape, jnp.float32).at[8:20, 9:16, 9:14].set(2.)

    def loss(eps, **options):
        return jnp.sum(sim.forward(eps_override=eps, n_steps=STEPS, skip_preflight=True, **options).time_series[:, 0] ** 2)

    with jax.default_device(devices[0]):
        one = np.asarray(jax.grad(loss)(design))
    several = np.asarray(jax.grad(lambda eps: loss(eps, distributed=True, devices=devices))(design))
    assert np.any(one)
    measured = []
    try:
        compare(one, several, record='gradient', kind='accumulated', measurements=measured)
    finally:
        record_property('measurements', [(m['record'], m['relative'], m['relative_bar']) for m in measured])


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
@pytest.mark.parametrize('port', ['lumped', 'wire'])
def test_user_results(gpu_pair, port, graded, record_property):
    check_results(list(gpu_pair), port, graded, record_property)


def test_override_gradient(gpu_pair, record_property):
    check_gradient(list(gpu_pair), record_property)
