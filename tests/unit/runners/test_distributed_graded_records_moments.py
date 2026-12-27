"""Graded volume moments use the shared pre-E snapshot and owned weights.
The graded-x mesh is uniform under the slab because the monitor refuses graded in-plane cells."""
import numpy as np
import pytest
from rfx.current_moments import current_moment_far_field
from tests._multi_device_scene import host_devices
from tests.unit.runners._graded_records_scene import radiating_model, pair, measure, record, mutation_result, with_bars

X_OUTSIDE_SLAB = np.r_[1e-3, 1.2e-3, 1.1e-3, np.full(10, 1e-3), .7e-3, 1e-3]
X_SLAB = ((3.3e-3, 1e-3, 1e-3), (12.3e-3, 7e-3, 7e-3))


def compare(sim, n_devices, entry):
    """A vacuum ez source has zero E_phi by symmetry, so its noise cannot set the field scale."""
    one, many = pair(sim, n_devices, entry)
    actual, expected = many.current_moment_data[0], one.current_moment_data[0]
    monitor = one.current_moment_monitor
    assert actual.shape == expected.shape == (2, monitor.n_blocks, 3, monitor.n_weights)
    theta, phi = np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 11)
    ff = [current_moment_far_field(r, theta, phi) for r in (one, many)]
    peaks = []
    for count, field in zip((1, n_devices), ff, strict=True):
        assert field.E_theta.shape == field.E_phi.shape == (2, len(theta), len(phi)), count
        theta_peak = float(np.max(np.abs(field.E_theta)))
        phi_peak = float(np.max(np.abs(field.E_phi)))
        assert 0 < theta_peak < np.inf and phi_peak <= 1e-6 * theta_peak, (
            'moment bar: ez cross-polarization', count, theta_peak, phi_peak)
        peaks.append({'E_theta': theta_peak, 'E_phi': phi_peak})
    field_peak = max(peaks[0].values())
    values = {'moments': measure(actual, expected)}
    for name in ('E_theta', 'E_phi'):
        value = measure(getattr(ff[1], name), getattr(ff[0], name))
        value.update(component_peak=peaks[0][name], device_peak=peaks[1][name],
                     peak=field_peak, relative=value['max_abs'] / field_peak)
        values[name] = value
    return with_bars(values, 'relative_peak'), many


@pytest.mark.parametrize('n_devices', [2, 3])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_moments(n_devices, entry):
    sim, grid, seam = radiating_model('cpml', n_devices, grading='z')
    sim.add_current_moment_monitor((2e-3, 1e-3, 1e-3), (12e-3, 7e-3, 7e-3),
        block_size=2e-3, freqs=[3e9, 7e9])
    values, _ = compare(sim, n_devices, entry)
    record('moments', dict(boundary='cpml', devices=n_devices, entry=entry, shape=grid.shape), values)
    assert values['moments']['peak'] > 0
    assert all(v['passed'] for v in values.values()), ('moment bar', values)


@pytest.mark.parametrize('n_devices', [2, 3])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_moments_x_graded_outside_slab(n_devices, entry):
    """Owned x rows carry their own x spacing where the x cells are graded.
    The slab first row uses the graded dual spacing (1.1 mm + 1 mm) / 2 while the remaining rows use 1 mm."""
    sim, grid, seam = radiating_model('cpml', n_devices, profile=X_OUTSIDE_SLAB)
    sim.add_current_moment_monitor(*X_SLAB, block_size=2e-3, freqs=[3e9, 7e9])
    values, many = compare(sim, n_devices, entry)
    m = many.current_moment_monitor
    inv = np.asarray(m.inv_dx_e, dtype=np.float64)
    np.testing.assert_allclose(inv, np.r_[2 / 2.1e-3, np.full(inv.size - 1, 1 / 1e-3)], rtol=1e-6)
    assert all(m.i_lo < k * seam < m.i_hi for k in range(1, n_devices)), (m.i_lo, m.i_hi, seam)
    record('moments', dict(boundary='cpml', devices=n_devices, entry=entry, shape=grid.shape,
                           mesh='x graded outside the slab'), values)
    assert values['moments']['peak'] > 0
    assert all(v['passed'] for v in values.values()), ('moment bar', values)


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_graded_cells_under_the_slab_refused_on_devices(entry):
    """Graded x cells under the slab: refused on several devices as on one."""
    sim, _, _ = radiating_model('cpml', 2)
    sim.add_current_moment_monitor((2e-3, 1e-3, 1e-3), (12e-3, 7e-3, 7e-3),
        block_size=2e-3, freqs=[3e9, 7e9])
    with pytest.raises(NotImplementedError, match='uniform in-plane mesh'):
        getattr(sim, entry)(n_steps=24, skip_preflight=True, devices=host_devices(2),
                            **({'distributed': True} if entry == 'forward' else {}))


def _wrong_parts(monkeypatch, mutation):
    from rfx.runners._distributed_records import MomentRecords
    original = MomentRecords.__init__
    def wrong(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if mutation == 'double_weights':
            self.parts = [m._replace(w_ex=2*m.w_ex, w_ey=2*m.w_ey, w_ez=2*m.w_ez) for m in self.parts]
        else:
            self.parts = [m._replace(inv_dx_e=self.monitor.inv_dx_e[:m.i_hi - m.i_lo]) for m in self.parts]
    monkeypatch.setattr(MomentRecords, '__init__', wrong)


@pytest.mark.parametrize('mutation', ['previous_e', 'double_weights'])
def test_moment_mutations(mutation, monkeypatch):
    from rfx.runners._distributed_records import MomentRecords
    if mutation == 'previous_e':
        original = MomentRecords.update
        def wrong(self, buffer, state, dt, step, *, ranks, previous, operands):
            return original(self, buffer, state, dt, step, ranks=ranks,
                            previous=self.prepare(state, ranks=ranks), operands=operands)
        monkeypatch.setattr(MomentRecords, 'update', wrong)
    else:
        _wrong_parts(monkeypatch, mutation)
    with pytest.raises(AssertionError, match='moment bar') as failure:
        test_moments(2, 'run')
    mutation_result('moments', mutation, failure.value)


@pytest.mark.parametrize('mutation', ['x_spacing_from_slab_start', 'double_weights'])
def test_x_graded_moment_mutations(mutation, monkeypatch):
    _wrong_parts(monkeypatch, mutation)
    with pytest.raises(AssertionError, match='moment bar') as failure:
        test_moments_x_graded_outside_slab(2, 'run')
    mutation_result('moments', mutation, failure.value)
