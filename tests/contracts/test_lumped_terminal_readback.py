"""Independent tiny lattice contacts and an explicitly bounded zero-clock pilot."""
from dataclasses import asdict
import json
from threading import Lock
import time

import numpy as np
import pytest

from rfx import Simulation
from rfx.geometry.csg import Box


class Unsampled:
    def __call__(self, time):
        raise AssertionError('terminal preparation sampled a source')


def scene(component='ez', *, excite=True):
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .016), dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_port((.008, .008, .008), component, impedance=50.,
                 excite=excite, waveform=Unsampled() if excite else None)
    return sim


def test_self_referential_waveform_is_unsampled():
    waveform = Unsampled()
    waveform.owner = waveform
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_port((.008,) * 3, 'ez', impedance=50., waveform=waveform)
    report = sim.port_terminal_readback()
    assert report.ports[0].load.application_state == 'applied'
    assert waveform.owner is waveform


def test_zero_clock_pilot(monkeypatch):
    import resource
    import rfx.model.terminal_readback as reader
    original = reader._report
    metrics = []
    def observed(request):
        result = original(request)
        metrics.append(dict(preparation_seconds=request.preparation_seconds,
            traversal_seconds=request.graph_seconds, vertices=request.vertex_count,
            edges=request.edge_count, grid_shape=list(request.root.grid.shape)))
        return result
    monkeypatch.setattr(reader, "_report", observed)
    sim = scene()
    started = time.perf_counter()
    report = sim.port_terminal_readback()
    first = time.perf_counter() - started
    started = time.perf_counter()
    again = sim.port_terminal_readback()
    repeated = time.perf_counter() - started
    assert asdict(report) == asdict(again)
    assert report.schema == 'rfx.port_terminal_readback'
    assert report.schema_version == 1
    assert report.resolved_lane == 'run_uniform'
    assert report.ports[0].load.application_state == 'applied'
    assert report.ports[0].lower.node_index == [4, 4, 4]
    assert report.ports[0].upper.node_index == [4, 4, 5]
    print(json.dumps(dict(first_call_seconds=first, repeated_call_seconds=repeated,
        record_bytes=len(json.dumps(asdict(report)).encode()),
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        device_peak='UNMEASURED', preparations=metrics, time_steps=0)), flush=True)


@pytest.mark.parametrize('component,axis', [('ex', 0), ('ey', 1), ('ez', 2)])
def test_polarity_and_absent_endpoints(component, axis):
    record = scene(component).port_terminal_readback().ports[0]
    expected = [4, 4, 4]
    expected[axis] += 1
    assert record.lower.role == 'V_minus'
    assert record.upper.role == 'V_plus'
    assert record.upper.node_index == expected
    assert record.lower.contact_state == record.upper.contact_state == 'no_contact'
    assert record.relation is None


def sheet_scene(count):
    unit = 1 / 1024
    domain = (16 * unit,) * 3
    sheets = [Box((33 * unit / 10, 33 * unit / 10, z * unit),
                  (127 * unit / 10, 127 * unit / 10, z * unit)) for z in (8, 10)[:count]]
    sim = Simulation(freq_max=10e9, domain=domain, dx=2 * unit, boundary='pec',
                     cpml_layers=0)
    sim.add_port((8 * unit,) * 3, 'ez', impedance=50., waveform=Unsampled())
    for sheet in sheets:
        sim.add(sheet, material='pec')
    return sim


def test_sheets_touch_the_two_terminals_through_tangential_edges():
    record = sheet_scene(2).port_terminal_readback().ports[0]
    assert record.lower.contact_state == record.upper.contact_state == 'contact'
    assert record.lower.owner_ids == ['geometry[0]']
    assert record.upper.owner_ids == ['geometry[1]']
    assert record.relation == 'distinct_components'
    assert record.lower.position_m == [8 / 1024] * 3
    assert record.upper.position_m == [8 / 1024, 8 / 1024, 10 / 1024]


def test_local_read_has_owners_without_partition():
    sim = sheet_scene(1)
    report = sim.port_terminal_readback(graph=False)
    assert report.graph_status == 'not_requested'
    record = report.ports[0]
    assert record.lower.owner_ids == ['geometry[0]']
    assert record.lower.component_id is None
    assert record.relation is None
    json.dumps(asdict(report), allow_nan=False)


def test_remote_wire_path_unions_shared_vertices():
    from rfx.geometry.csg import PolylineWire
    sim = scene()
    sim.add(PolylineWire(((.004, .008, .008), (.008, .008, .008)), radius=0), material='pec')
    sim.add(PolylineWire(((.008, .008, .010), (.012, .008, .010)), radius=0), material='pec')
    first = sim.port_terminal_readback().ports[0]
    assert first.relation == 'distinct_components'
    sim.add(PolylineWire(((.004, .008, .008), (.004, .008, .010),
                          (.012, .008, .010)), radius=0), material='pec')
    second = sim.port_terminal_readback().ports[0]
    assert second.relation == 'same_component'
    assert second.lower.owner_ids == second.upper.owner_ids == ['geometry[0]', 'geometry[1]', 'geometry[2]']


def test_pre_release_and_applied_load_are_separate_facts():
    sim = scene()
    sim.add(Box((.004, .004, .004), (.012, .012, .012)), material='pec')
    port = sim.port_terminal_readback().ports[0]
    assert port.pre_release_pec is True
    assert port.post_release_pec is False
    assert port.edge_state == 'active'
    assert port.load.application_state == 'applied'
    assert port.relation == 'same_component'


def test_boundary_contacts_of_a_normal_port_and_tangential_refusal():
    from dataclasses import replace
    from rfx.errors import RfxRefusal
    sim = scene('ex')
    sim._ports[0] = replace(sim._ports[0], position=(0., .008, .008))
    port = sim.port_terminal_readback().ports[0]
    assert port.lower.contact_state == 'contact'
    assert port.upper.contact_state == 'no_contact'
    assert 'boundary[x_lo]' in port.lower.owner_ids
    assert port.edge_state == 'active'
    sim._ports[0] = replace(sim._ports[0], component='ez')
    with pytest.raises(RfxRefusal, match='PEC wall'):
        sim.port_terminal_readback()


def test_absorber_backing_final_suppression_keeps_stamp_facts():
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='cpml', cpml_layers=2)
    sim.add_port((-.004, .008, .008), 'ez', impedance=50., excite=False,
                 allow_in_absorber=True)
    port = sim.port_terminal_readback().ports[0]
    assert port.edge_state == 'suppressed'
    assert port.load.application_state == 'suppressed'
    assert port.load.own_sigma_s_per_m == 10.
    assert 'boundary[x_lo]' in port.lower.owner_ids


def test_moved_declaration_recomputes_fingerprint_without_mutating_live_state():
    from dataclasses import replace
    sim = scene()
    declarations = list(sim._ports)
    state = dict(vars(sim))
    first = sim.port_terminal_readback()
    assert list(vars(sim)) == list(state)
    assert all(vars(sim)[key] is value for key, value in state.items())
    assert sim._ports == declarations
    sim._ports[0] = replace(sim._ports[0], position=(.006, .008, .008))
    second = sim.port_terminal_readback()
    assert first.realization_fingerprint != second.realization_fingerprint
    assert second.ports[0].resolved_edge_index == [3, 4, 4]


def test_preflight_local_advisory_is_present_without_global_graph(monkeypatch):
    import rfx.model.terminal_readback as reader
    original = reader._graph
    modes = []
    def observed(*args, **kwargs):
        modes.append(kwargs['global_graph'])
        return original(*args, **kwargs)
    monkeypatch.setattr(reader, '_graph', observed)
    report = scene().preflight()
    finding, = [f for f in report if f.code == 'lumped.terminal_missing_contact']
    assert finding.source == '_validate_cfg_lumped_terminal_contact'
    assert modes and modes == [False] * len(modes)


def test_hand_graph_vertex_connectivity_ignores_diagonal_cell_proximity(monkeypatch):
    from types import SimpleNamespace
    from rfx.model.terminal_readback import _graph
    shape = (5, 5, 5)
    first = [np.zeros(shape, bool) for _ in range(3)]
    second = [np.zeros(shape, bool) for _ in range(3)]
    first[0][1, 2, 2] = True
    second[2][2, 2, 2] = True
    grid = SimpleNamespace(shape=shape, pec_faces=set(), pmc_faces={f'{a}_{s}' for a in 'xyz' for s in ('lo', 'hi')})
    sim = SimpleNamespace(_geometry=[], _ports=[])
    def entry(label, masks):
        return SimpleNamespace(label=label, kind='wire', edges=lambda periodic, shape: masks)
    entries = [entry('geometry[0]', first), entry('geometry[1]', second)]
    context = SimpleNamespace(_entries=entries, omitted_pec_products=[])
    monkeypatch.setattr('rfx.model.realization_context.context_from_conductors', lambda *a, **kw: context)
    root = SimpleNamespace(grid=grid, periodic=(False,) * 3, sheet_impedance=(), geometry_masks={},
                           pec_edges=tuple(a | b for a, b in zip(first, second)))
    _, _, components, owners, reasons, _, _, _ = _graph(sim, root, global_graph=True)
    assert not reasons
    assert components[1, 2, 2] == components[2, 2, 3]
    assert owners[components[1, 2, 2]] == {'geometry[0]', 'geometry[1]'}
    second[2][2, 2, 2] = False
    second[2][2, 3, 2] = True
    root.pec_edges = tuple(a | b for a, b in zip(first, second))
    _, _, components, _, reasons, _, _, _ = _graph(sim, root, global_graph=True)
    assert not reasons
    assert components[1, 2, 2] != components[2, 3, 2]


def test_invariant_axis_never_invents_upper_node():
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     mode='2d_tmz', boundary='pec', cpml_layers=0)
    sim.add_port((.008, .008, 0.), 'ez', impedance=50., excite=False)
    report = sim.port_terminal_readback()
    port = report.ports[0]
    assert report.graph_status == 'unavailable'
    assert port.upper.node_index is None
    assert port.upper.contact_state == 'unavailable'
    assert port.relation is None
    assert port.load.own_sigma_s_per_m == 10.
    assert port.load.application_state == 'unavailable'


def test_f0_sheet_names_its_unavailable_operator():
    sim = scene('ex')
    sim.add_thin_conductor(Box((0., 0., .008), (.016, .016, .008)),
                           surface_impedance_f0=5e9)
    port = sim.port_terminal_readback().ports[0]
    assert port.lower.contact_state == 'unavailable'
    assert port.load.own_sigma_s_per_m == 10.
    assert port.load.application_state == 'unavailable'
    assert port.edge_state == 'unavailable'
    assert any('surface_impedance_f0' in reason for reason in port.load.unavailable_reasons)


def test_f0_contact_reads_realized_sheet_operator_and_attributes_multiple_sheets(monkeypatch):
    from dataclasses import replace

    from rfx.model.conductors import RealizedConductors, SheetConductors
    from rfx.model.terminal_readback import _Preparation

    def reason(index):
        return f'thin_conductor[{index}]: finite-conductivity contact operator'

    sim = scene('ex')
    sim.add_thin_conductor(Box((0., 0., .008), (.016, .016, .008)),
                           surface_impedance_f0=5e9)
    terminal = sim.port_terminal_readback().ports[0].lower
    assert terminal.contact_state == 'unavailable'
    assert terminal.unavailable_reasons == [reason(0)]

    complete = _Preparation.complete
    def empty_sheet(request, grid, materials, edges, faces, **kwargs):
        root = request.root
        assert root.sheet_operator is not None
        empty = np.zeros(grid.shape, dtype=bool)
        operator = replace(root.sheet_operator, mask_ex=empty, mask_ey=empty, mask_ez=empty)
        request.root = replace(root, sheet_operator=operator)
        return complete(request, grid, materials, edges, faces, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_Preparation, 'complete', empty_sheet)
        terminal = sim.port_terminal_readback().ports[0].lower
        assert terminal.contact_state == 'no_contact'
        assert terminal.unavailable_reasons == []

    sheet_context = SheetConductors.sheet_context
    sheet_context_calls = []
    def observe_sheet_context(conductors, masks):
        sheet_context_calls.append(conductors)
        return sheet_context(conductors, masks)

    def unexpected_realized_sheet_context(root, masks):
        pytest.fail('Preflight called RealizedConductors.sheet_context')

    with monkeypatch.context() as patch:
        patch.setattr(SheetConductors, 'sheet_context', observe_sheet_context)
        patch.setattr(RealizedConductors, 'sheet_context', unexpected_realized_sheet_context)
        preflight = sim.preflight()
    assert sheet_context_calls
    finding, = [f for f in preflight if f.code == 'lumped.terminal_contact_unavailable']
    assert reason(0) in finding

    two_ports = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                           boundary='pec', cpml_layers=0, snap='declared')
    for y, y_lo, y_hi in ((.004, .002, .006), (.012, .010, .014)):
        two_ports.add_port((.008, y, .008), 'ex', impedance=50., excite=False)
        two_ports.add_thin_conductor(Box((.004, y_lo, .008), (.012, y_hi, .008)),
                                     surface_impedance_f0=5e9)
    first, second = two_ports.port_terminal_readback().ports
    for index, port in enumerate((first, second)):
        for terminal in (port.lower, port.upper):
            assert terminal.contact_state == 'unavailable'
            assert terminal.unavailable_reasons == [reason(index)]


def test_traced_accessor_has_named_refusal():
    import jax
    from dataclasses import replace
    from rfx._traced_refusal import TracedStructureRefusal
    def objective(x):
        sim = scene()
        sim._ports[0] = replace(sim._ports[0], position=(x, .008, .008))
        return sim.port_terminal_readback().ports[0].load.own_sigma_s_per_m
    with pytest.raises(TracedStructureRefusal, match='concrete|host-only'):
        jax.jit(objective)(.008)


def test_periodic_seam_uses_physical_endpoint_and_equivalence():
    from rfx.boundaries.spec import BoundarySpec
    from rfx import PolylineWire
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
        boundary=BoundarySpec(x='periodic', y='pec', z='pec'), cpml_layers=0)
    sim.add_port((.014, .008, .008), 'ex', impedance=50., waveform=Unsampled())
    sim.add(PolylineWire(((0., .004, .008), (0., .012, .008)), radius=0), material='pec')
    sim.add(PolylineWire(((.014, .004, .008), (.014, .012, .008)), radius=0), material='pec')
    with pytest.raises(NotImplementedError, match='periodic axes'):
        sim.port_terminal_readback()
    port = sim.port_terminal_readback(execution='forward').ports[0]
    assert port.lower.node_index == [7, 4, 4]
    assert port.upper.node_index == [8, 4, 4]
    assert port.upper.periodic_equivalent_index == [0, 4, 4]
    assert port.upper.position_m == [.016, .008, .008]
    assert port.lower.owner_ids == ['geometry[1]']
    assert port.upper.owner_ids == ['geometry[0]']
    assert port.relation == 'distinct_components'


def test_declaration_reorder_preserves_partition():
    from rfx import PolylineWire
    sim = scene()
    sim.add(PolylineWire(((.004, .008, .008), (.008, .008, .008)), radius=0), material='pec')
    sim.add(PolylineWire(((.008, .008, .010), (.012, .008, .010)), radius=0), material='pec')
    original = sim.port_terminal_readback().ports[0]
    sim._geometry.reverse()
    reordered = sim.port_terminal_readback().ports[0]
    assert original.relation == reordered.relation == 'distinct_components'
    assert original.lower.owner_ids == reordered.upper.owner_ids == ['geometry[0]']
    assert original.upper.owner_ids == reordered.lower.owner_ids == ['geometry[1]']


def test_subgrid_preserves_observed_fine_stamp_without_coarse_certification():
    sim = scene(excite=False)
    sim.add_refinement((.004, .012), ratio=2, validation='research')
    port = sim.port_terminal_readback().ports[0]
    assert port.lower.contact_state == port.upper.contact_state == 'unavailable'
    assert port.lower.node_index is port.upper.node_index is None
    assert port.load.own_sigma_s_per_m == 20.
    assert port.load.primal_length_m == .001
    assert port.load.own_stamp_stage == 'subgridded fine stamp'
    assert port.load.application_state == 'unavailable'
    assert port.relation is None


def test_excited_subgrid_keeps_source_unsampled_before_unavailable_return():
    sim = scene()
    sim.add_refinement((.004, .012), ratio=2, validation='research')
    port = sim.port_terminal_readback().ports[0]
    assert port.load.own_sigma_s_per_m == 20.
    assert port.edge_state == port.load.application_state == 'unavailable'
    assert port.lower.node_index is port.upper.node_index is None


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_explicit_upml_boundary_spec_names_unavailable_edge_operator(execution):
    from rfx.boundaries.spec import BoundarySpec
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary=BoundarySpec(x='upml', y='upml', z='upml'), cpml_layers=2)
    sim.add_port((.008,) * 3, 'ez', impedance=50., waveform=Unsampled())
    port = sim.port_terminal_readback(execution=execution).ports[0]
    assert port.load.own_sigma_s_per_m == 10.
    assert port.edge_state == port.load.application_state == 'unavailable'
    assert 'UPML final E operator is not attributed' in port.unavailable_reasons


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_conformal_boundary_does_not_certify_a_staircase_contact(execution):
    from rfx.boundaries.spec import Boundary, BoundarySpec
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002, cpml_layers=0,
                     boundary=BoundarySpec(x=Boundary('pec', 'pec', conformal=True),
                                           y='pec', z='pec'))
    sim.add_port((.008,) * 3, 'ez', impedance=50., waveform=Unsampled())
    port = sim.port_terminal_readback(execution=execution).ports[0]
    assert port.lower.contact_state == port.upper.contact_state == 'unavailable'
    assert port.relation is None
    assert any('conformal' in reason for reason in port.unavailable_reasons)


def test_finite_conductivity_contact_is_unavailable_with_known_scalar_load():
    from tests.contracts.test_lumped_terminal_load_readback import bulk_scene
    port = bulk_scene(50.).port_terminal_readback().ports[0]
    assert port.lower.contact_state == port.upper.contact_state == 'unavailable'
    assert port.relation is None
    assert any('finite-conductivity contact' in reason for reason in port.unavailable_reasons)
    assert port.edge_state == 'active'
    assert port.load.application_state == 'applied'


@pytest.mark.parametrize('operand,reason', [
    ('nonbinary', 'nonbinary edge keep'),
    ('missing', 'final component material row unavailable'),
    ('tensor', 'tensor/conformal E operator'),
    ('wall-loss', 'wall-loss E-row replacement'),
])
def test_injected_final_boundary_operands_are_explicitly_unavailable(monkeypatch, operand, reason):
    """Exercise the boundary defensively; the accessor does not accept occupancy overrides."""
    from dataclasses import replace
    from types import SimpleNamespace
    import rfx.model.terminal_readback as reader
    original = reader._Preparation.complete
    def injected(request, grid, materials, edges, faces, **kwargs):
        if operand == 'nonbinary':
            materials = materials._replace(edge_keep=tuple(np.full(grid.shape, .5, np.float32) for _ in range(3)))
        elif operand == 'missing':
            sigma = (*materials.components.sigma_update[:2], None)
            materials = materials._replace(components=replace(materials.components, sigma_update=sigma))
        elif operand == 'tensor':
            tensor = SimpleNamespace(eps=np.asarray(2., np.float32))
            materials = materials._replace(components=replace(materials.components, tensor=tensor))
        else:
            from rfx.model.wall_loss import WallOperator
            mask = np.zeros(grid.shape, bool)
            mask[4, 4, 4] = True
            operator = WallOperator(None, None, mask, None, frozenset())
            request.root = replace(request.root, sheet_operator=operator)
        return original(request, grid, materials, edges, faces, **kwargs)
    monkeypatch.setattr(reader._Preparation, 'complete', injected)
    port = scene().port_terminal_readback().ports[0]
    assert port.edge_state == port.load.application_state == 'unavailable'
    assert reason in port.unavailable_reasons
    assert reason in port.load.unavailable_reasons
    assert port.load.own_sigma_s_per_m == 10.
    assert port.load.aggregate_owner_ids == ['port[0]']
    if operand == 'missing':
        assert port.load.effective_operator['sigma_s_per_m'] is None
        assert port.load.effective_operator['storage_dtype'] is None


def test_refined_preflight_advisory_never_uses_a_coarse_terminal_graph(monkeypatch):
    import rfx.model.terminal_readback as reader
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('refined preflight built a coarse terminal graph')
    monkeypatch.setattr(reader, '_graph', forbidden)
    sim = scene(excite=False)
    sim.add_refinement((.004, .012), ratio=2, validation='research')
    report = sim.preflight()
    findings = [f for f in report if f.code.startswith('lumped.terminal_')]
    assert len(findings) == 1
    assert findings[0].code == 'lumped.terminal_contact_unavailable'
    assert 'subgrid terminal mapping unavailable' in str(findings[0])
    assert calls == []


def test_invalid_endpoint_preflight_boundary_refuses_before_graph(monkeypatch):
    """The ordinary field_index high-face clamp makes this a defensive boundary case."""
    from types import SimpleNamespace
    import rfx.model.terminal_readback as reader
    sim = scene('ex', excite=False)
    root = sim._campaign_ctx().realized()
    monkeypatch.setattr(sim, '_campaign_ctx', lambda: SimpleNamespace(
        error=None, assembly_error=None, realized=lambda **kwargs: root))
    monkeypatch.setattr('rfx.model.conductors.preview_port_stages', lambda sim, root: root)
    monkeypatch.setattr('rfx._internal._grid_metric.field_index', lambda *args: (8, 4, 4))
    calls, warnings = [], []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('invalid endpoint reached a terminal graph')
    monkeypatch.setattr(reader, '_graph', forbidden)
    warning_sink = SimpleNamespace(warn=lambda message, **kwargs: warnings.append(message))
    sim._validate_cfg_lumped_terminal_contact(warning_sink)
    assert len(warnings) == 1
    assert warnings[0].code == 'lumped.terminal_contact_unavailable'
    assert 'outside physical node spine' in str(warnings[0])
    assert calls == []


def test_graded_pmc_plane_neither_supplies_contact_nor_connects_pec_bodies():
    from rfx.boundaries.spec import BoundarySpec
    unit = 1 / 1024
    widths = np.array([2., 2., 2., 1.75, 2.25, 2., 2., 2.]) * unit
    sim = Simulation(freq_max=10e9, domain=(16 * unit,) * 3, dx=2 * unit,
                     dy_profile=widths, cpml_layers=0,
                     boundary=BoundarySpec(x='pmc', y='pec', z='pec'))
    sim.add_port((0., 12 * unit, 8 * unit), 'ez', excite=False)
    sim.add_port((0., 4 * unit, 8 * unit), 'ez', excite=False)
    for solid in (
        Box((0., 2 * unit, 6 * unit), (6 * unit, 6 * unit, 8 * unit)),
        Box((0., 2 * unit, 10 * unit), (6 * unit, 6 * unit, 12 * unit)),
    ):
        sim.add(solid, material='pec')

    report = sim.port_terminal_readback()
    assert report.resolved_lane == 'run_nonuniform'
    empty, connected = report.ports
    assert empty.lower.contact_state == empty.upper.contact_state == 'no_contact'
    assert empty.lower.owner_ids == empty.upper.owner_ids == []
    assert connected.lower.owner_ids == ['geometry[0]']
    assert connected.upper.owner_ids == ['geometry[1]']
    assert connected.relation == 'distinct_components'
    findings = [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')]
    assert len(findings) == 1
    assert findings[0].code == 'lumped.terminal_missing_contact'
    assert 'port[0]' in str(findings[0])
    assert str(findings[0]).count('owners=[]') == 2


@pytest.mark.parametrize('target', ['face', 'solid'])
def test_wall_loss_prevents_ideal_terminal_contact(target):
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    if target == 'face':
        sim.add_port((0., .008, .008), 'ex', excite=False)
        loss = {'faces': 'x_lo'}
        owner = 'boundary[x_lo]'
    else:
        sim.add_port((.008,) * 3, 'ez', excite=False)
        solid = Box((.004, .004, .004), (.012, .012, .008))
        sim.add(solid, material='pec')
        loss = {'shape': solid}
        owner = 'geometry[0]'
    ideal = sim.port_terminal_readback()
    assert ideal.ports[0].lower.contact_state == 'contact'
    assert owner in ideal.ports[0].lower.owner_ids

    sim.add_wall_loss(sigma_bulk=5.8e7, f0=5e9, **loss)
    for graph in (True, False):
        report = sim.port_terminal_readback(graph=graph)
        lower = report.ports[0].lower
        assert lower.contact_state == 'unavailable'
        assert any('wall-loss' in reason for reason in lower.unavailable_reasons)
    findings = [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')]
    assert len(findings) == 1
    assert findings[0].code == 'lumped.terminal_contact_unavailable'
    assert 'wall-loss' in str(findings[0])


@pytest.mark.parametrize('plane,touches', [(4, True), (2, False)])
def test_lossless_pinned_sheet_has_exact_entry_provenance(plane, touches):
    sim = scene(excite=False)
    sim.add_pinned_sheet(plane_index=plane, i_range=(2, 6), j_range=(2, 6))
    report = sim.port_terminal_readback()
    assert report.graph_status == 'complete'
    lower = report.ports[0].lower
    assert lower.contact_state == ('contact' if touches else 'no_contact')
    assert lower.owner_ids == (['pinned_sheet[0]'] if touches else [])


def test_drude_pole_is_a_finite_conductivity_contact_operator():
    from rfx.materials.lorentz import drude_pole
    sim = scene(excite=False)
    sim.add_material('drude', sigma=0., lorentz_poles=[drude_pole(5e10, 1e10)])
    sim.add(Box((.004,) * 3, (.012,) * 3), material='drude')
    lower = sim.port_terminal_readback().ports[0].lower
    assert lower.contact_state == 'unavailable'
    assert any('Drude finite-conductivity' in reason for reason in lower.unavailable_reasons)


@pytest.mark.parametrize("execution", ["run", "forward"])
@pytest.mark.parametrize("self_rooted", [False, True])
def test_readback_leaves_retained_geometry_uncopied(monkeypatch, execution, self_rooted):
    from rfx._declarations import declaration_at_dx

    sim = scene()
    if self_rooted:
        sim = declaration_at_dx(sim, caller="terminal readback")
    expected = sim.port_terminal_readback(execution=execution)
    retained = sim.realized_geometry()

    def reject_copy(memo):
        raise AssertionError("readback copied the retained geometry")

    monkeypatch.setitem(vars(retained), "__deepcopy__", reject_copy)
    assert asdict(sim.port_terminal_readback(execution=execution)) == asdict(expected)
    assert sim.realized_geometry() is retained


def test_readback_shares_a_locked_unsampled_waveform_and_isolates_simulation():
    waveform = Unsampled()
    waveform.lock = Lock()
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_port((.008,) * 3, 'ez', waveform=waveform)
    entry = sim._ports[0]
    state = vars(sim).copy()
    assert sim.port_terminal_readback().ports[0].load.application_state == 'applied'
    assert vars(sim).keys() == state.keys()
    assert all(vars(sim)[key] is value for key, value in state.items())
    assert sim._ports[0] is entry
    assert entry.waveform is waveform


def test_subgrid_preserves_colocated_one_cell_and_wire_stamp_owners():
    sim = scene(excite=False)
    sim.add_port((.008,) * 3, 'ez', excite=False)
    sim.add_port((.008,) * 3, 'ez', extent=.002, excite=False)
    sim.add_port((.012, .008, .008), 'ez', excite=False)
    sim.add_refinement((.004, .012), ratio=2, validation='research')
    ports = sim.port_terminal_readback().ports
    assert [p.port_id for p in ports] == ['port[0]', 'port[1]', 'port[3]']
    for port in ports[:2]:
        assert port.load.aggregate_owner_ids == ['port[0]', 'port[1]', 'port[2]']
        assert port.load.application_state == 'unavailable'
    assert ports[2].load.aggregate_owner_ids == ['port[3]']


def test_subgrid_refuses_readback_without_a_one_cell_lumped_port():
    from rfx.errors import RfxUnsupported
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_refinement((.004, .012), ratio=2, validation='research')
    with pytest.raises(RfxUnsupported, match='without one-cell lumped ports'):
        sim.port_terminal_readback()


@pytest.mark.parametrize('metrics,expect_finite_conductance', [
    ([1e-200, 1e100, 1e100], False),
    ([1., 1e-310, 1.], True),
])
def test_subgrid_unavailable_report_omits_nonfinite_conductance_and_resistance(
        monkeypatch, metrics, expect_finite_conductance):
    from rfx.model.terminal_readback import _Preparation
    original = _Preparation.unavailable

    def inject_metrics(request, root, lane, reason, *, materials):
        request.stamps['port[0]']['metrics'] = metrics
        return original(request, root, lane, reason, materials=materials)

    monkeypatch.setattr(_Preparation, 'unavailable', inject_metrics)
    sim = scene(excite=False)
    sim.add_refinement((.004, .012), ratio=2, validation='research')
    report = sim.port_terminal_readback()
    load = report.ports[0].load
    if expect_finite_conductance:
        assert 0 < load.own_conductance_s < np.finfo(np.float64).tiny
    else:
        assert load.own_conductance_s is None
    assert load.own_resistance_ohm is None
    json.dumps(asdict(report), allow_nan=False)


def test_zero_layer_upml_does_not_replace_the_e_row():
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='upml', cpml_layers=0)
    sim.add_port((.008,) * 3, 'ez', excite=False)
    port = sim.port_terminal_readback().ports[0]
    assert port.edge_state == 'active'
    assert port.load.application_state == 'applied'


@pytest.mark.parametrize('declaration', ['wall_loss', 'pinned_sheet', 'msl_port'])
def test_fingerprint_tracks_operator_declarations_with_fixed_products(declaration):
    from rfx.model.terminal_readback import _fingerprint
    sim = scene(excite=False)
    root = sim._campaign_ctx().realized()
    before = _fingerprint(sim, root, {}, {})
    if declaration == 'wall_loss':
        sim.add_wall_loss(sigma_bulk=5.8e7, f0=5e9, faces='x_lo')
    elif declaration == 'pinned_sheet':
        sim.add_pinned_sheet(plane_index=2, i_range=(2, 6), j_range=(2, 6))
    else:
        sim.add_msl_port((.004, .008, .004), width=.004, height=.002, excite=False)
    assert _fingerprint(sim, root, {}, {}) != before


def test_only_upper_endpoint_touches_pec_in_both_readers():
    unit = 1 / 1024
    sim = sheet_scene(0)
    sim.add(Box((33 * unit / 10, 33 * unit / 10, 10 * unit),
                (127 * unit / 10, 127 * unit / 10, 10 * unit)), material='pec')
    port, = sim.port_terminal_readback().ports
    assert port.lower.contact_state == 'no_contact'
    assert port.upper.contact_state == 'contact'
    assert port.upper.node_index == [4, 4, 5]
    assert port.upper.owner_ids == ['geometry[0]']
    finding, = [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')]
    assert finding.code == 'lumped.terminal_missing_contact'
    assert "V_minus node=(4, 4, 4), owners=[]" in str(finding)
    assert "V_plus node=(4, 4, 5), owners=['geometry[0]']" in str(finding)


def test_pec_contacts_take_precedence_over_fr4_at_both_terminals():
    unit = 1 / 1024
    sim = sheet_scene(2)
    sim.add(Box((0., 0., 8 * unit), (16 * unit, 16 * unit, 10 * unit)), material='fr4')
    port, = sim.port_terminal_readback().ports
    assert port.lower.contact_state == port.upper.contact_state == 'contact'
    assert port.lower.owner_ids == ['geometry[0]']
    assert port.upper.owner_ids == ['geometry[1]']
    assert port.lower.unavailable_reasons == port.upper.unavailable_reasons == []
    assert port.relation == 'distinct_components'
    assert [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')] == []


def test_preflight_flags_only_the_fr4_terminal_without_pec_contact():
    unit = 1 / 1024
    sim = sheet_scene(1)
    sim.add(Box((0., 0., 8 * unit), (16 * unit, 16 * unit, 10 * unit)), material='fr4')
    port, = sim.port_terminal_readback().ports
    reason = 'geometry[1]: finite-conductivity contact operator'
    assert port.lower.contact_state == 'contact'
    assert port.lower.owner_ids == ['geometry[0]']
    assert port.lower.component_id is not None
    assert port.lower.unavailable_reasons == []
    assert port.upper.contact_state == 'unavailable'
    assert port.upper.owner_ids == []
    assert port.upper.component_id is None
    assert port.upper.unavailable_reasons == [reason]
    assert port.relation is None
    finding, = [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')]
    assert finding.code == 'lumped.terminal_contact_unavailable'
    assert f'V_plus: {reason}' in str(finding)
    assert 'V_minus' not in str(finding)


@pytest.mark.parametrize('body', ['volume', 'film'])
def test_lossy_body_only_invalidates_the_terminal_it_touches(body):
    unit = 1 / 1024
    sim = sheet_scene(2)
    baseline, = sim.port_terminal_readback().ports
    sim.add_port((2 * unit, 2 * unit, 8 * unit), 'ez', impedance=50., excite=False)
    sim.add_port((14 * unit, 14 * unit, 8 * unit), 'ez', impedance=50., excite=False)
    if body == 'volume':
        sim.add_material('loss', eps_r=2., sigma=100.)
        sim.add(Box((.5 * unit, .5 * unit, 6 * unit),
                    (3.5 * unit, 3.5 * unit, 8 * unit)), material='loss')
        reason = 'geometry[2]: finite-conductivity contact operator'
    else:
        sim.add_thin_conductor(
            Box((0., 0., 8 * unit), (4 * unit, 4 * unit, 8 * unit)),
            sigma_bulk=100., thickness=unit / 2)
        reason = 'thin_conductor[0]: finite-conductivity contact operator'
    untouched, touched, floating = sim.port_terminal_readback().ports
    assert untouched.lower == baseline.lower
    assert untouched.upper == baseline.upper
    assert untouched.relation == baseline.relation == 'distinct_components'
    assert touched.lower.contact_state == 'unavailable'
    assert touched.lower.component_id is None
    assert touched.lower.owner_ids == []
    assert touched.lower.unavailable_reasons == [reason]
    assert touched.upper.contact_state == 'no_contact'
    assert touched.upper.unavailable_reasons == []
    assert touched.relation is None
    assert floating.lower.contact_state == floating.upper.contact_state == 'no_contact'
    unavailable, missing = [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')]
    assert unavailable.code == 'lumped.terminal_contact_unavailable'
    assert f'port[1] terminal contact unavailable: V_minus: {reason}' in str(unavailable)
    assert 'V_plus node=(1, 1, 5), owners=[]' in str(unavailable)
    assert missing.code == 'lumped.terminal_missing_contact'
    assert 'port[2] post-release local terminal contacts' in str(missing)


@pytest.mark.parametrize('traced', [False, True])
@pytest.mark.parametrize('override,dtype', [
    ('pec_mask_override', 'bool'),
    ('pec_occupancy_override', 'float32'),
])
def test_forward_reports_call_local_pec_contact_override(monkeypatch, override, dtype, traced):
    import jax
    import jax.numpy as jnp

    sim = scene(excite=False)
    findings = []
    gate = sim._run_preflight_gate

    def observe(issues, **kwargs):
        findings.extend(f for f in issues if f.code.startswith('lumped.terminal_'))
        return gate(issues, **kwargs)

    monkeypatch.setattr(sim, '_run_preflight_gate', observe)
    mask = jnp.zeros(sim._campaign_ctx().grid.shape, dtype=dtype)
    def forward(value):
        sim.forward(n_steps=2, **{override: value})

    with pytest.warns(UserWarning, match=f'terminal contact unavailable: active {override}'):
        if traced:
            jax.make_jaxpr(forward)(mask)
        else:
            forward(mask)
    finding, = findings
    assert finding.code == 'lumped.terminal_contact_unavailable'
    assert finding.source == '_validate_cfg_lumped_terminal_contact'
    assert override in str(finding)
    terminal_finding, = [f for f in sim.preflight() if f.code.startswith('lumped.terminal_')]
    assert terminal_finding.code == 'lumped.terminal_missing_contact'
