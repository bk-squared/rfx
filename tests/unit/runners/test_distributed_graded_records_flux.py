"""Graded normal-H interpolation and post-assembly dual-area quadrature."""
import pytest
from rfx.probes.probes import flux_spectrum
from tests.unit.runners._graded_records_scene import model, coordinate, pair, measure, record, with_bars


def add_flux(sim, grid, seam):
    for axis, index in ((0, seam - 1), (0, seam), (1, grid.shape[1] // 2)):
        sim.add_flux_monitor(axis='xyz'[axis], coordinate=coordinate(grid, axis, index),
            freqs=[3e9, 7e9], name=f'{axis}/{index}', dft_window='hann')


@pytest.mark.parametrize('n_devices', [2, 3])
@pytest.mark.parametrize('boundary', ['pec', 'cpml'])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_flux(boundary, n_devices, entry):
    """The relative-peak bar allows CPML wrapped-step compile-form rounding with byte-equal operands."""
    sim, grid, seam = model(boundary, n_devices)
    add_flux(sim, grid, seam)
    one, many = pair(sim, n_devices, entry)
    names = {f'0/{seam - 1}', f'0/{seam}', f'1/{grid.shape[1] // 2}'}
    assert set(one.flux_monitors) == names
    assert set(many.flux_monitors) == names
    values = {}
    for name, expected in one.flux_monitors.items():
        actual = many.flux_monitors[name]
        for component in ('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft', 'dA', 'dA2'):
            got, reference = getattr(actual, component), getattr(expected, component)
            assert got.shape == reference.shape, (name, component)
            values[f'{name}/{component}'] = measure(got, reference)
        power, reference_power = flux_spectrum(actual), flux_spectrum(expected)
        assert power.shape == reference_power.shape, name
        values[f'{name}/power'] = measure(power, reference_power)
    with_bars(values, 'relative_peak' if boundary == 'cpml' else 'array_equal')
    with_bars({name: value for name, value in values.items()
               if name.endswith(('/dA', '/dA2'))}, 'array_equal')
    record('flux', dict(boundary=boundary, devices=n_devices, entry=entry, shape=grid.shape), values)
    assert max(row['peak'] for name, row in values.items() if name.endswith('/power')) > 0
    assert all(row['passed'] for row in values.values()), ('flux bar', values)
