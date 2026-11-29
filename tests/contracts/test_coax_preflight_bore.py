"""Shared coax metal, prepared-product isolation and solver-field equality."""
import copy
from dataclasses import FrozenInstanceError, replace
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.errors import RfxRefusal
from rfx.geometry.csg import Box
from rfx.model.coax_metal import CoaxMetal
from rfx.model.conductors import PreparedSolve
from tests.contracts.test_coax_junction_advisory import a1
from tests.contracts.test_coax_port_model_and_drive import scene
from tests.contracts.test_coax_port_s import short_scene


def check_seam(metal, root):
    for axis, (actual, expected) in enumerate(zip(metal.edges, root.pec_edges, strict=True)):
        expected = np.asarray(expected)
        assert actual.dtype == expected.dtype == np.dtype(bool)
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes(), axis


@pytest.mark.parametrize('builder', [a1, short_scene], ids=['a1', 'short_scene'])
@pytest.mark.parametrize('route', ['standalone', 'lent'])
def test_metal_matches_run_seam(monkeypatch, builder, route):
    sim = builder()
    seen = []
    if route == 'standalone':
        seen.append(sim._campaign_ctx().metal())
    else:
        original = Simulation._validate_simulation_config

        def capture(reader):
            ctx = reader._campaign_ctx()
            assert ctx._assembly_lent
            seen.append(ctx.metal())
            return original(reader)

        monkeypatch.setattr(Simulation, '_validate_simulation_config', capture)
    sim.run(n_steps=1, compute_s_params=False)
    assert len(seen) == 1
    check_seam(seen[0], sim._coax_geometry[1])


def check_isolation(metal, sim, root, before, containers, mappings, tables, table_rows, record, record_before):
    assert isinstance(metal, CoaxMetal)
    assert vars(sim).keys() == before.keys()
    for name, expected in before.items():
        assert getattr(sim, name) is expected, name
    for name, expected in containers.items():
        actual = getattr(sim, name)
        assert len(actual) == len(expected), name
        assert all(a is b for a, b in zip(actual, expected)), name
    for name, expected in mappings.items():
        assert getattr(sim, name) == expected, name
    assert root._realization_tables is tables
    assert len(tables) == len(table_rows)
    for actual, (expected, lane, rows, findings) in zip(tables, table_rows):
        assert actual is expected
        assert actual.lane == lane
        assert actual.rows == rows
        assert actual.findings == findings
    assert root._realization_record is record
    assert vars(record) == record_before


def test_staging_preserves_prepared_input():
    sim = a1()
    sim.add_material("pin7_dielectric", eps_r=2.2)
    prepared = PreparedSolve(sim)
    root = prepared.realized()
    ctx = sim._campaign_ctx()
    ctx._realized = root
    before = vars(sim).copy()
    containers = {name: tuple(value) for name, value in before.items() if isinstance(value, list)}
    mappings = {name: value.copy() for name, value in before.items() if isinstance(value, dict)}
    assert mappings and sim._materials
    tables = root._realization_tables
    table_rows = tuple((table, table.lane, table.rows, list(table.findings)) for table in tables)
    record = root._realization_record
    assert tables and record is not None
    record_before = {name: copy.copy(value) for name, value in vars(record).items()}
    cells = np.asarray(root.pec_cells).copy()
    edges = tuple(edge.copy() for edge in root.edges)
    materials = tuple(np.asarray(value).copy() for value in jax.tree.leaves(root.materials))
    metal = ctx.metal()
    check_isolation(metal, sim, root, before, containers, mappings, tables, table_rows, record, record_before)
    assert prepared.take() is root
    assert root.coax_bore_release is None
    np.testing.assert_array_equal(root.pec_cells, cells)
    for actual, expected in zip(root.edges, edges, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(jax.tree.leaves(root.materials), materials, strict=True):
        np.testing.assert_array_equal(actual, expected)


def check_cached(first, second):
    assert first is second


def test_metal_cached_and_preflight_idempotent():
    sim = a1()
    ctx = sim._campaign_ctx()
    check_cached(ctx.metal(), ctx.metal())
    reports = [[(item.code, item.severity, str(item)) for item in sim.preflight()]
               for _ in range(2)]
    assert reports[0] == reports[1]


def check_product_identity(ctx, root):
    fault = None
    metal = None
    try:
        metal = ctx.metal()
    except Exception as exc:
        fault = exc
    assert fault is None, repr(fault)
    assert metal is root


def reject_stage(*args, **kwargs):
    raise AssertionError("fallback reached coax_port_metal")


def test_no_coax_returns_product(monkeypatch):
    sim = scene()
    sim._coaxial_ports.clear()
    ctx = sim._campaign_ctx()
    monkeypatch.setattr("rfx.model.coax_metal.coax_port_metal", reject_stage)
    check_product_identity(ctx, ctx.realized())


def test_metal_refuses_product_reads():
    metal = a1()._campaign_ctx().metal()
    assert isinstance(metal, CoaxMetal)
    for name in ('materials', 'sheet_impedance', 'realization_table', '_realization_tables',
                 '_realization_record', 'assembly_entries', 'stamped_entities'):
        with pytest.raises(AttributeError):
            getattr(metal, name)
    with pytest.raises(FrozenInstanceError):
        metal.lane = 'other'


def check_refusal_fallback(ctx, root):
    assert ctx.metal() is root


def test_base_refusal_returns_product(monkeypatch):
    sim = a1()
    ctx = sim._campaign_ctx()
    root = ctx.realized()

    def refuse(*args, **kwargs):
        raise RfxRefusal('coax stage refusal')

    monkeypatch.setattr('rfx.model.coax_port.coax_port_stage', refuse)
    check_refusal_fallback(ctx, root)


@pytest.mark.parametrize('case', ['nonuniform', 'none', 'stamped'])
def test_other_product_fallbacks(monkeypatch, case):
    if case == 'nonuniform':
        sim = scene(dz_profile=np.full(80, .0005))
        ctx = sim._campaign_ctx()
        assert ctx.lane == 'nonuniform'
    else:
        sim = a1()
        ctx = sim._campaign_ctx()
        if case == 'none':
            monkeypatch.setattr(ctx, 'realized', lambda: None)
        else:
            sim.run(n_steps=1, compute_s_params=False)
            ctx._realized = sim._coax_geometry[1]
            assert any(stage.stage == 'coax stamp' for stage in ctx._realized.provenance)
    monkeypatch.setattr('rfx.model.coax_metal.coax_port_metal', reject_stage)
    check_fallback(ctx)


def check_fallback(ctx):
    root = ctx.realized()
    fault = None
    metal = None
    try:
        metal = ctx.metal()
    except Exception as exc:
        fault = exc
    assert fault is None, repr(fault)
    assert metal is root


@pytest.mark.parametrize('array', ['cell', 'edge'])
@pytest.mark.parametrize('transform', ['grad', 'vmap', 'jit'])
def test_traced_arrays_return_product(monkeypatch, array, transform):
    sim = a1()
    original = sim._campaign_ctx()
    root = original.realized()

    monkeypatch.setattr('rfx.model.coax_metal.coax_port_metal', reject_stage)

    def read(value):
        ctx = copy.copy(original)
        traced = jnp.full(root.grid.shape, value)
        assert isinstance(traced, jax.core.Tracer)
        ctx._realized = replace(root, **({'pec_cells': traced} if array == 'cell'
            else {'pec_edges': (traced, *root.edges[1:])}))
        check_fallback(ctx)
        return value * value

    value = jnp.ones(2) if transform == 'vmap' else jnp.asarray(1.)
    jax.block_until_ready(getattr(jax, transform)(read)(value))


def test_unexpected_stage_exception_propagates(monkeypatch):
    ctx = a1()._campaign_ctx()

    def fail(*args, **kwargs):
        raise RuntimeError('stage fault')

    monkeypatch.setattr('rfx.model.coax_port.coax_port_stage', fail)
    with pytest.raises(RuntimeError, match='stage fault'):
        ctx.metal()


def test_same_commit_fields_bit_identical():
    results = [a1().run(n_steps=20, compute_s_params=False, skip_preflight=skip)
               for skip in (False, True)]
    jax.block_until_ready([result.state for result in results])
    for component in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
        left, right = [np.asarray(getattr(result.state, component)) for result in results]
        difference = float(np.max(np.abs(left - right)))
        print(f'same-commit {component}: max |difference| = {difference}', file=sys.stderr)
        assert left.tobytes() == right.tobytes()



def test_coax_gate_keeps_runner_realization_table(monkeypatch):
    sim = a1()
    reports = []
    original = sim._run_preflight_gate

    def gate(report, **kwargs):
        reports.append(report)
        return original(report, **kwargs)

    monkeypatch.setattr(sim, "_run_preflight_gate", gate)
    result = sim.run(n_steps=1, compute_s_params=False)
    assert len(reports) == 1
    assert reports[0].realization_table is result.realized_geometry.realization_table




def check_preflight_delivery(report, products, fixture, snap):
    assert not {'assembly_refusal', 'campaign_statics_unavailable'} & {item.code for item in report}
    assert products and all(product is not None for product in products)
    if fixture == 'box' and snap == 'strict':
        errors = [item for item in report if item.code == 'realization' and item.severity == 'error']
        assert len(errors) == 1
        assert 'geometry[1] (volume): x extent miss +0.6 cells (+11.1111111111 %)' in str(errors[0])


def check_delivery(observed, expected):
    assert observed == expected


@pytest.mark.parametrize('fixture,code', [('box', 'realization'), ('sheet', 'sheet_effective_size')])
@pytest.mark.parametrize('snap', ['declared', 'strict'])
@pytest.mark.parametrize('order,declared,strict', [
    (('preflight', 'rg'), ('Pw', 'R'), ('Pe', 'R')),
    (('rg', 'rg'), ('W', 'R'), ('E', 'E')),
    (('run', 'rg'), ('W', 'R'), ('E', 'E')),
    (('rg', 'run'), ('W', 'W'), ('E', 'E')),
], ids=['preflight-rg', 'rg-rg', 'run-rg', 'rg-run'])
def test_finding_delivery_order_table(monkeypatch, fixture, code, snap, order, declared, strict):
    """Pin 1/12b: JA-B at 0114987fb9, rfx/records/20261124-coax-junction-audit/jab/{rows.jsonl,compare.txt}."""
    from rfx.errors import RfxRefusal

    sim = a1()
    sim._snap = snap
    if fixture == 'box':
        sim.add(Box((.0103, .0103, .0203), (.0157, .0157, .0251)), material="pec")
    else:
        sim.add(Box((.0103, .0103, .0300), (.0157, .0157, .0300)), material="pec")
    products = []
    from rfx.preflight.realization import _CampaignStaticsContext
    original = _CampaignStaticsContext.realized

    def capture(ctx, *args, **kwargs):
        product = original(ctx, *args, **kwargs)
        products.append(product)
        return product

    monkeypatch.setattr(_CampaignStaticsContext, 'realized', capture)
    observed = []
    for operation in order:
        report_items = []
        raised = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if operation == 'preflight':
                    report = sim.preflight()
                    report_items = [(issue.code, issue.severity) for issue in report if issue.code == code]
                    check_preflight_delivery(report, products, fixture, snap)
                elif operation == 'rg':
                    sim.realized_geometry()
                else:
                    sim.run(n_steps=1, compute_s_params=False)
            except RfxRefusal:
                raised = True
        count = sum(getattr(item.message, 'code', None) == code for item in caught)
        observed.append((raised, count, report_items))
    outcomes = {
        'W': (False, 1, []), 'R': (False, 0, []), 'E': (True, 0, []),
        'Pw': (False, 0, [(code, 'warning')]),
        'Pe': (False, 0, [(code, 'error')]),
    }
    expected = declared if snap == 'declared' else strict
    check_delivery(observed, [outcomes[value] for value in expected])


@pytest.mark.parametrize('route', ['standalone', 'lent'])
def test_bore_probe_is_live(monkeypatch, route):
    """Pin 2: JA-B jab/rows.jsonl at rfx/records/20261124-coax-junction-audit, base 0114987fb9: port_in_pec warning, geometry[0]/probe[0]."""
    sim = a1()
    port = sim._coaxial_ports[0]
    sim.add_probe(tuple(v + d for v, d in zip(port.position, (3e-3, 0., -1e-3))), component='ex')
    report = preflight_route(monkeypatch, sim, route)
    check_bore_report(report)


def check_bore_report(report):
    assert not [item for item in report if item.code == 'port_in_pec' and 'probe[0]' in item.subjects]


@pytest.mark.parametrize('route', ['standalone', 'lent'])
def test_tip_probe_names_stamp(monkeypatch, route):
    """Pin 3: JA-B jab/rows.jsonl at rfx/records/20261124-coax-junction-audit, base 0114987fb9: no port_in_pec item."""
    sim = a1()
    sim.add_probe(sim._coaxial_ports[0].position, component='ez')
    report = preflight_route(monkeypatch, sim, route)
    check_tip_report(report)


def preflight_route(monkeypatch, sim, route):
    if route == 'standalone':
        return sim.preflight()
    reports = []
    original = sim._run_preflight_gate

    def gate(report, **kwargs):
        reports.append(report)
        return original(report, **kwargs)

    monkeypatch.setattr(sim, '_run_preflight_gate', gate)
    sim.run(n_steps=1, compute_s_params=False)
    assert len(reports) == 1
    return reports[0]


def check_tip_report(report):
    items = [item for item in report if item.code == 'port_in_pec' and 'probe[0]' in item.subjects]
    assert len(items) == 1
    assert items[0].severity == 'warning'
    assert items[0].subjects == ('probe[0]', 'coaxial_port[0]')
    assert "['coaxial_port[0]']" in str(items[0])
    assert 'unknown' not in str(items[0])


def test_lumped_preflight_keeps_product():
    """Pin 4: JA-B jab/rows.jsonl at rfx/records/20261124-coax-junction-audit, base 0114987fb9: returns port_in_pec/pec_box_one_cell warnings."""
    sim = a1()
    port = sim._coaxial_ports[0]
    sim.add_port(tuple(v + d for v, d in zip(port.position, (-10e-3, -10e-3, -1e-3))),
                 component='ex', impedance=50.)
    fault = None
    report = []
    try:
        report = sim.preflight()
    except Exception as exc:
        fault = exc
    check_lumped_report(fault, report)


def check_lumped_report(fault, report):
    assert fault is None, repr(fault)
    assert [(item.code, item.severity) for item in report] == [
        ('port_in_pec', 'warning'), ('pec_box_one_cell', 'warning')]
    assert report[0].subjects == ('geometry[0]', 'port[0]')


def test_declared_short_is_info():
    """Pin 5: JA-B jab/rows.jsonl at rfx/records/20261124-coax-junction-audit, base 0114987fb9: three warnings, no errors or infos."""
    check_short_report(short_scene().preflight())


def check_short_report(report):
    assert [item.code for item in report if item.severity == 'error'] == []
    assert [item.code for item in report if item.severity == 'warning'] == [
        'no_sources', 'pec_box_one_cell', 'thin_absorber']
    infos = [item for item in report if item.severity == 'info']
    assert [(item.code, item.severity, item.subjects, str(item)) for item in infos] == [
        ('coax_declared_short', 'info', ('geometry[0]', 'coaxial_port[0]'),
         'coaxial_port[0]: the pin touches geometry[0], named in terminates=; '
         'this is a declared short at the reference plane.')]


def test_named_pin_contact_is_not_short():
    """Pin 13: JA-B jab/rows.jsonl at rfx/records/20261124-coax-junction-audit, base 0114987fb9: no_sources/thin_absorber warnings, no short."""
    from rfx.geometry.port_termination import resolve_terminates
    sim = scene()
    contact = Box((.0055, .0055, .001), (.0065, .0065, .002))
    sim.add(contact, material='pec')
    sim._coaxial_ports[0] = sim._coaxial_ports[0]._replace(pin_length=.001,
        terminates=resolve_terminates(sim, contact, port='test contact'))
    check_pin_contact_report(sim.preflight())


def check_pin_contact_report(report):
    assert not [item for item in report if item.code == 'coax_declared_short']
    assert [(item.code, item.severity) for item in report] == [
        ('no_sources', 'warning'), ('thin_absorber', 'warning')]


@pytest.mark.parametrize('transform', ['make_jaxpr', 'grad'])
@pytest.mark.parametrize('coax', [False, True], ids=['no-coax', 'coax'])
def test_traced_graded_preflight_preserves_base_context(transform, coax):
    """Base 0114987fb9: assembly_error None and these four report rows on both traces."""
    observed = []

    def objective(profile):
        sim = Simulation(freq_max=10e9, domain=(.012,) * 3, dx=.001, boundary='pec',
                         dz_profile=profile, dt=.2*.001/299792458., dt_min_cell=.0005)
        if coax:
            sim.add_coaxial_port((.006, .006, .002), face='top')
        report = sim.preflight()
        ctx = sim._campaign_ctx()
        observed.append((ctx.error, ctx.assembly_error,
                         [(item.code, item.severity, str(item)) for item in report]))
        return jnp.sum(profile * profile)

    getattr(jax, transform)(objective)(jnp.full(12, .001))
    assert len(observed) == 1
    check_traced_preflight(*observed[0])


def check_traced_preflight(error, assembly_error, report):
    assert error == 'traced-mesh'
    assert assembly_error is None
    assert report == [
        ('not_judged_traced', 'warning',
         'not judged: _validate_mesh_quality reads a traced input (Simulation(dz_profile))'),
        ('no_sources', 'warning',
         'No sources, ports, TFSF, or waveguide/Floquet/MSL ports configured. Simulation will produce zero fields.'),
        ('not_judged_traced', 'warning',
         'not judged: _validate_cfg_multiband_grading reads a traced input (Simulation(dz_profile))'),
        ('not_judged_traced', 'warning',
         'not judged: _validate_cfg_graded_box_rasterization reads a traced input (Simulation(dz_profile))'),
    ]
