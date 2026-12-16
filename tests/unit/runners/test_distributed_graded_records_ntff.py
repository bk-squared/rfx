"""NTFF surface placement, far field and G5 derived patterns.
The declared domain lengths equal the solved lengths of the graded mesh."""
import numpy as np
import pytest
import jax.numpy as jnp
from rfx import CustomWaveform, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.measurement.farfield import compute_far_field
from rfx.farfield import directivity, radiation_pattern
from tests._multi_device_scene import host_devices
from tests.unit.runners._graded_records_scene import pair, measure, record, with_bars


DOMAIN = (15e-3, 9e-3, 10e-3)
SOURCE = (5.1e-3, 2.7e-3, 4.3e-3)
PROBE = (10.2e-3, 5.6e-3, 6.7e-3)
BOX = ((1.7e-3, 1.3e-3, 2.2e-3), (14.1e-3, 7.1e-3, 8.1e-3))


def add_box(sim):
    """Retain the box used by the separate gradient, pole and one-device tests."""
    sim.add_ntff_box((2e-3, 1e-3, 1e-3), (12e-3, 7e-3, 7e-3), freqs=[3e9, 7e9])


def ntff_model(boundary, n_devices):
    host_devices(n_devices)
    faces = (BoundarySpec(x=Boundary('cpml', 'cpml', 2, 4),
                          y=Boundary('cpml', 'cpml', 3, 2),
                          z=Boundary('cpml', 'cpml', 2, 3)) if boundary == 'cpml' else 'pec')
    sim = Simulation(freq_max=15e9, domain=DOMAIN, dx=1e-3, boundary=faces,
                     dx_profile=np.r_[1e-3, np.linspace(.85e-3, 1.15e-3, 13), 1e-3])
    sim.add_source(SOURCE, 'ez', amplitude_kind='field',
                   waveform=lambda t: jnp.exp(-((t-1.2e-11)/5e-12)**2))
    sim.add_probe(PROBE, 'ez')
    return sim, sim._build_nonuniform_grid()


FREQUENCIES = (3e9, 7e9)
FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')
RESIDUALS = tuple('c_' + name for name in FACES)


def _pulse(t):
    envelope = jnp.sin(jnp.pi * t / 7e-11) ** 2
    return jnp.where((t > 0) & (t < 7e-11), envelope * jnp.sin(2 * jnp.pi * 3e9 * t), 0.0)


def _exact_model():
    domain, source = (0.03,) * 3, (0.015,) * 3
    box = ((0.006,) * 3, (0.024,) * 3)
    sim = Simulation(domain=domain, freq_max=10e9, dx=0.003, boundary='cpml', cpml_layers=3,
                     dz_profile=np.array([0.0025] * 4 + [0.0035] * 4 + [0.003] * 2))
    sim.add_source(source, 'ez', waveform=CustomWaveform(_pulse), amplitude_kind='current')
    sim.add_ntff_box(*box, freqs=list(FREQUENCIES))
    return sim, dict(domain=domain, source=source, probe=None, box=box)


def _check_faces(result, exact):
    box, data = result.ntff_box, result.ntff_data
    np.testing.assert_array_equal(box.freqs, np.array(FREQUENCIES, dtype=np.float32))
    assert data._fields == FACES + RESIDUALS
    x, y, z = box.i_hi - box.i_lo, box.j_hi - box.j_lo, box.k_hi - box.k_lo
    assert min(x, y, z) > 0
    for face in FACES:
        extent = {'x': (y, z), 'y': (x, z), 'z': (x, y)}[face[0]]
        for name in (face, 'c_' + face):
            a = np.asarray(getattr(data, name))
            assert a.shape == (len(FREQUENCIES), *extent, 4), (name, a.shape)
            assert np.iscomplexobj(a) and np.isfinite(a).all(), name
            if exact or name == face:
                assert np.any(a, axis=(1, 2, 3)).all(), name


def _patterns(result, exact):
    theta, phi = np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 11)
    field = compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi)
    arrays = dict(E_theta=field.E_theta, E_phi=field.E_phi)
    angular_shape = (len(FREQUENCIES), len(theta), len(phi))
    for name, a in arrays.items():
        assert a.shape == angular_shape and np.iscomplexobj(a), name
        assert np.isfinite(a).all() and np.any(a, axis=(1, 2)).all(), name
    for function in (directivity, radiation_pattern):
        a = function(field)
        shape = (len(FREQUENCIES),) if function is directivity else angular_shape
        assert a.shape == shape and np.isfinite(a).all(), function.__name__
        arrays[function.__name__] = a if exact else 10 ** (a / 10)
    return arrays


@pytest.mark.parametrize('n_devices', [2, 3])
@pytest.mark.parametrize('scene', ['cpml_z', 'cpml'])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_ntff(scene, n_devices, entry):
    """Test exact z-graded arithmetic separately from asymmetric x-graded parity."""
    exact = scene == 'cpml_z'
    if exact:
        devices = host_devices(n_devices)
        sim, metadata = _exact_model()
        call = getattr(sim, entry)
        one = call(n_steps=24)
        many = call(n_steps=24, devices=devices, **({'distributed': True} if entry == 'forward' else {}))
        assert one.grid.shape == (17, 17, 17)
        assert one.ntff_box[:6] == (5, 11, 5, 11, 5, 11)
    else:
        sim, _ = ntff_model('cpml', n_devices)
        sim.add_ntff_box(*BOX, freqs=list(FREQUENCIES))
        metadata = dict(domain=DOMAIN, source=SOURCE, probe=PROBE, box=BOX)
        one, many = pair(sim, n_devices, entry)
    grid = one.grid
    assert grid.shape == many.grid.shape
    for a, b in zip(one.ntff_box, many.ntff_box, strict=True):
        np.testing.assert_array_equal(a, b)
    for result in (one, many):
        _check_faces(result, exact)
    names = FACES + RESIDUALS if exact else FACES
    values = {name: measure(getattr(many.ntff_data, name), getattr(one.ntff_data, name))
              for name in names}
    expected, actual = (_patterns(result, exact) for result in (one, many))
    values.update({name: measure(actual[name], ref) for name, ref in expected.items()})
    with_bars(values, 'array_equal' if exact else 'relative_peak')
    record('ntff', dict(boundary='cpml', devices=n_devices, entry=entry, shape=grid.shape,
        **metadata, grading='z' if exact else 'x',
        pattern_scale='dB(i)' if exact else 'linear_power',
        face_depths=[(getattr(grid, f'pad_{a}_lo'), getattr(grid, f'pad_{a}_hi')) for a in 'xyz']), values)
    assert max(v['peak'] for v in values.values()) > 0
    assert all(v['passed'] for v in values.values()), ('NTFF bar', values)
