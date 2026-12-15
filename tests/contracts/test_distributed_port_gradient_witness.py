"""Each complex S11 derivative must survive two extensions of the port record."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box
from rfx.ringdown import gradient_witness
from rfx.sources.sources import _wire_port_live_cells, wire_port_from_entry
from tests._multi_device_scene import host_devices
from tests.unit.runners.test_distributed_nu_ports import BINS, evaluate, scene


pytestmark = pytest.mark.distributed


def _sensitivity(sim, grid, steps, devices):
    def reflection(eps_r):
        eps = jnp.full(grid.shape, eps_r, jnp.float32)
        result = evaluate(sim, 'forward', steps, devices, eps)
        assert result.time_series.shape[0] == steps
        assert result.s_params.shape == (1, 1, len(BINS))
        return result.s_params[0, 0], result.freqs

    eps_r = jnp.asarray(1.7, jnp.float32)
    s11, gradient, freqs = jax.jvp(reflection, (eps_r,), (jnp.ones_like(eps_r),), has_aux=True)
    np.testing.assert_array_equal(freqs, BINS)
    values = np.asarray([s11, gradient], dtype=np.complex128)
    assert np.isfinite(values).all() and np.all(np.abs(values) > 0), values
    return values


@pytest.mark.parametrize('case', ['C1-seam', 'C2'], ids=['lumped', 'wire'])
def test_graded_port_longer_record(case):
    devices = host_devices(2)
    sim = scene(case, len(devices))
    sim.add_material('fill', eps_r=1.7, sigma=1.6)
    sim.add(Box((0., 0., 0.), sim._domain), material='fill')
    report = sim.preflight()
    print(report.format(), file=sys.stderr)
    assert report.ok
    grid = sim._build_nonuniform_grid()
    assert grid.shape == (25, 13, 11)
    if case == 'C2':
        cells, _, _ = _wire_port_live_cells(grid, wire_port_from_entry(sim._ports[0]))
        assert {cell[0] // 13 for cell in cells} == {0, 1}

    reference = {}
    for steps in (288, 432, 576):
        one = _sensitivity(sim, grid, steps, None)
        two = _sensitivity(sim, grid, steps, devices)
        error = np.abs(two - one) / np.abs(one)
        print(case, steps, 'one', one, 'two', two, 'relative', error, file=sys.stderr)
        assert np.all(error <= 1e-4), (case, steps, error)
        for count, gradient in enumerate((one[1], two[1]), start=1):
            if steps == 288:
                reference[count] = gradient
                continue
            short = reference[count]
            witness = gradient_witness(short, gradient, against='longer_record',
                                       bin_axis=0, bar=1e-2)
            change = np.abs(gradient - short) / np.abs(short)
            print(case, count, steps, 'relative to 288', change, file=sys.stderr)
            assert witness.judged and witness.ok, (case, count, steps, change, witness)
