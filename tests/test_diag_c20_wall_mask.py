import sys
import numpy as np
import pytest
from rfx import Box
from tests.contracts.test_cause_c20_coax_layout import short_scene, layout, _capture_build


@pytest.mark.parametrize('variant', ['none', 'zero', 'one_cell'])
def test_diag_wall_mask(variant, monkeypatch):
    dz = 1e-3
    sim = short_scene(dz, 141)
    grid, realized = layout(sim)
    cap = (realized.z_hi_index - grid.pad_z_lo) * dz
    if variant == 'zero':
        sim.add(Box((0., 0., cap), (.024, .024, cap)), material='pec')
    if variant == 'one_cell':
        sim.add(Box((0., 0., cap), (.024, .024, cap + dz)), material='pec')
    g, cells, entities = _capture_build(monkeypatch, sim, 'run')
    print('VARIANT', variant, 'shape', cells.shape, 'pads', g.pad_x_lo, g.pad_x_hi, g.pad_y_lo, g.pad_y_hi, g.pad_z_lo, g.pad_z_hi,
          'z_hi', realized.z_hi_index, 'ref', realized.reference_index, file=sys.stderr)
    for k in list(range(0, 8)) + list(range(realized.z_hi_index - 3, cells.shape[2])):
        if 0 <= k < cells.shape[2]:
            print('  k', k, 'pec', int(cells[:, :, k].sum()), 'of', cells.shape[0] * cells.shape[1], file=sys.stderr)
    print('  entities', [e.entity_id for e in entities][:40], file=sys.stderr)
