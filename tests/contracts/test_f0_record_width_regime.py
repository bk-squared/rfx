"""A PEC-like f0 sheet claims the measured free-edge span, a more resistive one its conducting width."""
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.core.yee import EPS_0, MU_0


@pytest.mark.parametrize('ratio', [0.999, 1.001], ids=['below', 'above'])
def test_f0_record_width_regime(ratio):
    dx, f0 = 1e-3, 9e9
    resistance = ratio * 1e-2 * np.sqrt(MU_0 / EPS_0)
    sim = Simulation(freq_max=10e9, domain=(10 * dx,) * 3, dx=dx,
                     boundary='pec', snap='declared')
    sim.add_thin_conductor(Box((2 * dx, 3 * dx, 5 * dx), (7 * dx, 8 * dx, 5 * dx)),
                           sigma_bulk=np.pi * f0 * MU_0 / resistance**2,
                           thickness=35e-6, surface_impedance_f0=f0)
    grid = sim._build_grid()
    nodes = np.arange(grid.ny, dtype=float) * float(grid.dx)
    offset = 0.25 * np.sqrt(2) * float(grid.dx) if ratio < 1 else 0.0
    expected = (nodes[3] - offset, nodes[8] + offset)
    record = sim.realized_geometry()
    entity = record.entities[0]
    assert entity.axes[1].bounds_m == pytest.approx(expected, rel=1e-9)
    assert entity.axes[1].extent_m == pytest.approx(expected[1] - expected[0], rel=1e-9)
    note = ('edge measured at σ 5.8e7 S/m; PEC-like regime up to 1e-2·η0 by rule, not measured between'
            if ratio < 1 else 'conducting width from weighted sheet edges')
    assert entity.edge_note == note
    row = record.realization_table.row('thin_conductor[0]')
    assert row.edge_note == note
    assert row.model == 'solved sheet edges'


@pytest.mark.parametrize('snap', ['strict', 'declared'])
@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
@pytest.mark.parametrize('path', ['preflight', 'run', 'skip_preflight'])
def test_above_threshold_width_includes_fractional_cells(snap, graded, path):
    """The two 0.85-cell overhangs are part of the measured width on both meshes."""
    import warnings

    from rfx.model.realization_verdict import judge_realization

    dx, f0 = 1e-3, 9e9
    resistance = 1.001 * 1e-2 * np.sqrt(MU_0 / EPS_0)
    profiles = {'dz_profile': np.full(10, dx)} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(10 * dx,) * 3, dx=dx,
                     boundary='pec', snap=snap, **profiles)
    sim.add_thin_conductor(Box((2.15 * dx, 3.15 * dx, 5 * dx),
                               (7.85 * dx, 8.85 * dx, 5 * dx)),
                           sigma_bulk=np.pi * f0 * MU_0 / resistance**2,
                           thickness=35e-6, surface_impedance_f0=f0)
    expected = (8.85 - 3.15) * dx
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if path == 'preflight':
            report = sim.preflight()
            assert not report.errors
            table = report.realization_table
            findings = [f for f in report if f.code == 'realization']
        else:
            result = sim.run(n_steps=1, compute_s_params=False,
                             skip_preflight=path == 'skip_preflight')
            table = result.realized_geometry.realization_table
            findings = [w.message for w in caught
                        if getattr(w.message, 'code', None) == 'realization']
    row = table.row('thin_conductor[0]')
    assert row.axes[1].realized_span_m == pytest.approx(expected)
    assert row.status == 'evaluated'
    assert not findings
    assert not any(f.severity == 'error' for f in table.findings)
    assert judge_realization(table, snap) == ()


@pytest.mark.parametrize('span,indices', [((.35, 10.), (1, 10)), ((4.8, 5.4), (5, 5))])
def test_periodic_weighted_width_distinguishes_all_nodes_from_a_full_period(span, indices):
    """The last node of a period may be the rim, and one node may carry both rims."""
    dx = 1e-3
    sim = Simulation(freq_max=10e9, domain=(10 * dx,) * 3, dx=dx,
                     boundary={'x': 'pec', 'y': 'periodic', 'z': 'pec'}, snap='strict')
    lo, hi = span
    sim.add_thin_conductor(Box((2 * dx, lo * dx, 5 * dx), (7 * dx, hi * dx, 5 * dx)),
                           sigma_bulk=1e2, thickness=35e-6, surface_impedance_f0=9e9)
    geometry = sim.realized_geometry()
    axis = geometry.entities[0].axes[1]
    assert axis.node_range == indices
    assert axis.bounds_m == pytest.approx((lo * dx, hi * dx))
    assert geometry.realization_table.row('thin_conductor[0]').axes[1].realized_span_m == pytest.approx(
        (hi - lo) * dx)
