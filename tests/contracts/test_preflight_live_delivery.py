"""Every live preflight delivery preserves the report's severity partition."""

import ast
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
import io
import inspect
from pathlib import Path
from types import SimpleNamespace
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Cylinder, Simulation
from rfx.preflight._common import PreflightWarning


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Site:
    """A named live-call occurrence, its public route and today's severity source."""

    path: str
    function: str
    count: int
    entry: str
    reason: str
    code: str | None = None


SITES = {
    'waveguide_graded': Site('rfx/sparams/waveguide.py', 'compute_waveguide_s_matrix', 1,
        'compute_waveguide_s_matrix (graded)',
        'rfx/preflight/waveguide.py:_validate_cfg_layout_from_band_low_edge: info audit delivered through the live sink'),
    'waveguide_uniform': Site('rfx/sparams/waveguide.py', 'compute_waveguide_s_matrix', 1,
        'compute_waveguide_s_matrix (uniform)',
        'rfx/preflight/waveguide.py:_validate_cfg_layout_from_band_low_edge: info audit delivered through the live sink'),
    'gate': Site('rfx/preflight/_impl.py', 'run_preflight_gate', 1, 'run',
        'rfx/preflight/_impl.py:303: issues.warnings excludes info'),
    'junction': Site('rfx/measurement/sparam_advisories.py', '_warn_junction_probe_clearance', 1,
        'compute_waveguide_s_matrix (port_reference_sims)',
        'rfx/measurement/sparam_advisories.py:1074: constructor defaults to warning',
        'port_junction_probe_clearance'),
    'wall': Site('rfx/boundaries/features.py', 'judge_wall_axes', 1, 'grid construction',
        'rfx/boundaries/features.py:238: constructor defaults to warning', 'wall_axis_off_node'),
    'aperture': Site('rfx/model/waveguide_modes.py', 'init_waveguide_port', 1, 'init_waveguide_port',
        'rfx/model/waveguide_modes.py:665: constructor defaults to warning',
        'waveguide_aperture_size_unchecked'),
    'film_unchecked': Site('rfx/model/thin_conductors.py', 'admit_dc_film', 1, 'admit_dc_film',
        'rfx/model/thin_conductors.py:290: constructor defaults to warning', 'dc_film_unchecked'),
    'film_area': Site('rfx/model/thin_conductors.py', '_check_dc_area', 1, 'admit_dc_film',
        'rfx/model/thin_conductors.py:372: literal warning severity', 'dc_film_area'),
    'realization': Site('rfx/model/realization_verdict.py', 'deliver_findings', 1, 'run (model admission)',
        'rfx/model/realization_verdict.py:384 deliver_findings forwards the judge at :154 and sheet-size findings from rfx/preflight/pec_geometry.py:1103,1467 through realization_verdict.py:348 and rfx/model/conductors.py:290; all warning or error', 'realization'),
    'volume_sheet': Site('rfx/preflight/volume_sheet.py', 'warn_volume_sheet_edge_mismatch', 1,
        'preflight', 'Coincident drawn spans with different realized edges are a warning',
        'volume_sheet_edge_mismatch'),
    'line_stub': Site('rfx/preflight/line_stub.py', '_warn_uninspectable', 1, 'require_no_resonant_line_stub',
        'rfx/preflight/line_stub.py:340: diagnostic msl.line_stub_inspection_unavailable is warning',
        'line_stub_inspection_unavailable'),
    'not_judged': Site('rfx/preflight/_not_judged.py', 'not_judged', 2, 'not_judged fallback',
        'rfx/preflight/_not_judged.py:231: literal warning severity', 'not_judged_traced'),
}
WAVEGUIDE_ROWS = ('waveguide_uniform', 'waveguide_graded')
INFO_CODES = {
    'mirror': (),
    'near_cutoff': ('layout_measured_from_band_low_edge', 'layout_measured_from_band_low_edge'),
}


@dataclass
class Captured:
    """The user's warnings/stdout and raw audit items from the same built planes."""

    caught: list
    output: str
    items: tuple = ()


class ReachedHook(Exception):
    """Stop after the delivery under test, before a field solve."""


def capture_waveguide(name, scene, monkeypatch, *, skip_preflight=False):
    """Build the measured thru on each lane and execute its actual live call."""
    from tests import _waveguide_chain_battery_fixture as F

    sim = F.build_simulation('thru', F.DX_LADDER[2])
    freqs = F.FREQS if scene == 'mirror' else np.linspace(6.75e9, 8.0e9, 9)
    sim._waveguide_ports[:] = [replace(e, freqs=jnp.asarray(freqs)) for e in sim._waveguide_ports]
    if name == 'waveguide_graded':
        sim._dx_profile = np.full(192, F.DX_LADDER[2])
    original = Simulation._preflight_waveguide_setup
    items = []

    def setup(owner, sink, **kwargs):
        original(owner, SimpleNamespace(warn=lambda item, **kw: items.append(item)), **kwargs)
        original(owner, sink, **kwargs)
        raise ReachedHook

    monkeypatch.setattr(Simulation, '_preflight_waveguide_setup', setup)
    output = io.StringIO()
    with redirect_stdout(output), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(ReachedHook):
            sim.compute_waveguide_s_matrix(n_steps=1,
                normalize='flux' if name == 'waveguide_graded' else False,
                skip_preflight=skip_preflight)
    return Captured(caught, output.getvalue(), tuple(items))


def capture_gate(monkeypatch):
    """Use the same sheet and run route as the C1–C4 gate contract."""
    from tests.contracts.test_run_preflight_gate_matches_report import capture_scene

    report, _, caught = capture_scene('sheet_plane_realized', monkeypatch)
    return Captured(caught, '', tuple(report.infos))


def capture_other(name, monkeypatch):
    """Reach each unchanged emitter with an existing scene, without planted severities."""
    output = io.StringIO()
    with redirect_stdout(output), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if name == 'junction':
            from tests.unit.sparams.test_waveguide_port_reference_sims import _tj_device, _tj_refs

            def stop(*args, **kwargs):
                raise ReachedHook

            monkeypatch.setattr('rfx.sparams.waveguide.extract_waveguide_s_matrix_flux', stop)
            freqs = jnp.linspace(4.5e9, 6.5e9, 3)
            with pytest.raises(ReachedHook):
                _tj_device(freqs, 5.5e9).compute_waveguide_s_matrix(
                    num_periods=8, normalize='flux', port_reference_sims=_tj_refs(freqs, 5.5e9))
        elif name == 'wall':
            from tests.unit.preflight.test_pec_face_short_of_domain_wall import _sim, A_WG, B_WG
            _sim(A_WG, B_WG)._campaign_ctx()
        elif name == 'aperture':
            from tests.unit.ports.test_waveguide_whole_plane_aperture import scene, _ports
            from rfx.sources.waveguide_port import init_waveguide_port
            grid, freqs, _ = scene.__wrapped__()
            init_waveguide_port(_ports(grid, 'y')[0], grid.dx, freqs)
        elif name == 'film_area':
            from tests.contracts.test_dc_film_admission import model, products
            sim, grid, _ = model(radius=2.5, centre=(24, 24), snap='declared')
            products(sim, grid)
        elif name == 'film_unchecked':
            from rfx.model.materials import assemble_cells

            def total(profile):
                sim = Simulation(10e9, (.048, .048, .024), dx=.001, boundary='pec',
                                 dz_profile=profile, snap='declared')
                sim.add_thin_conductor(Cylinder((.024, .024, .01227), .0105, 0),
                                       sigma_bulk=1 / (377 * 35e-6), thickness=35e-6)
                return jnp.sum(assemble_cells(sim, sim._build_nonuniform_grid())[0].sigma)

            jax.jit(jax.grad(total))(jnp.full(24, .001)).block_until_ready()
        elif name == 'realization':
            from tests.contracts.test_realization_one_rule import scene
            scene('pec_box', 'uniform_run').run(n_steps=1, skip_preflight=True, compute_s_params=False)
        elif name == 'volume_sheet':
            from rfx import Box
            sim = Simulation(10e9, (.020, .020, .010), dx=.001,
                             boundary='pec', snap='declared')
            sim.add(Box((.0042, .0042, .002), (.0118, .0118, .005)), material='pec')
            sim.add_thin_conductor(Box((.0042, .0042, .005), (.0118, .0118, .005)))
            sim.add_source((.002, .002, .007), component='ex', amplitude_kind='current')
            sim.run(n_steps=1, compute_s_params=False)
        elif name == 'line_stub':
            from tests.contracts.test_line_stub_admission_order import uninspectable
            from rfx.preflight.line_stub import require_no_resonant_line_stub
            require_no_resonant_line_stub(uninspectable())
        elif name == 'not_judged':
            from rfx.preflight._not_judged import preflight_scope, not_judged
            with preflight_scope(SimpleNamespace()):
                not_judged(None, 'delivery_check')
        else:
            raise AssertionError(name)
    return Captured(caught, output.getvalue())


def check_site(name, captured, scene=None, *, skip_preflight=False):
    """C3 forbids info in warnings; Cinfo pins each measured info print exactly once."""
    assert all(getattr(w.message, 'severity', None) != 'info' for w in captured.caught), 'C3: info emitted'
    for item in captured.items:
        if getattr(item, 'severity', None) == 'info':
            assert all(str(item) not in str(w.message) for w in captured.caught), 'C3: info in warning text'
    if name in WAVEGUIDE_ROWS:
        expected = ('record_shorter_than_far_boundary_round_trip',
                    'record_shorter_than_far_boundary_round_trip')
        collected = tuple(i.code for i in captured.items if i.severity != 'info')
        warned = [w.message for w in captured.caught if isinstance(w.message, PreflightWarning)]
        assert collected == expected, 'Cwarn: collected non-info audit codes drifted'
        assert tuple(i.code for i in warned) == expected, 'Cwarn: warned audit codes differ'
        assert tuple(i.severity for i in warned) == ('error', 'error'), 'Cwarn: error route differs'
        infos = [i for i in captured.items if i.severity == 'info']
        assert tuple(i.code for i in infos) == INFO_CODES[scene], 'Cinfo: measured scene drifted'
        if skip_preflight:
            assert '[PREFLIGHT]' not in captured.output, 'Cinfo: skipped call printed info'
        else:
            for item in infos:
                assert captured.output.splitlines().count(f'  [PREFLIGHT] {item}') == 1, 'Cinfo: print count'
    elif name == 'gate':
        assert tuple(i.code for i in captured.items) == ('sheet_plane_realized',), 'C3: sheet scene drifted'
    else:
        hits = [w.message for w in captured.caught if getattr(w.message, 'code', None) == SITES[name].code]
        assert hits and all(i.severity == 'warning' for i in hits), 'Cwarning: existing emitter not reached'


@pytest.mark.parametrize('name', WAVEGUIDE_ROWS)
@pytest.mark.parametrize('scene', ('mirror', 'near_cutoff'))
def test_waveguide_live_delivery(name, scene, monkeypatch):
    check_site(name, capture_waveguide(name, scene, monkeypatch), scene)


@pytest.mark.parametrize('name', WAVEGUIDE_ROWS)
@pytest.mark.parametrize('scene', ('mirror', 'near_cutoff'))
def test_skipped_waveguide_info_keeps_error_warnings(name, scene, monkeypatch):
    check_site(name, capture_waveguide(name, scene, monkeypatch, skip_preflight=True),
               scene, skip_preflight=True)


def test_gate_live_delivery(monkeypatch):
    check_site('gate', capture_gate(monkeypatch))


@pytest.mark.parametrize('name', tuple(n for n in SITES if n not in (*WAVEGUIDE_ROWS, 'gate')))
def test_existing_live_delivery(name, monkeypatch):
    check_site(name, capture_other(name, monkeypatch))


def test_live_sink_severity_partition():
    """Unknown severities remain warnings and error carriers retain their existing route."""
    from rfx.preflight import _live
    from rfx.preflight._common import PreflightErrorWarning, PreflightReport

    items = (PreflightWarning('advisory', severity='warning'),
             PreflightWarning('future tier', severity='future'),
             PreflightWarning('information', severity='info'),
             PreflightErrorWarning('blocking', severity='error'))
    output = io.StringIO()
    with redirect_stdout(output), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for item in items:
            _live.warn(item)
    assert [w.message for w in caught] == [items[0], items[1], items[3]]
    assert PreflightReport(items).warnings == [items[0], items[1]]
    assert output.getvalue() == '  [PREFLIGHT] information\n'


@pytest.mark.parametrize('bound', (False, True))
def test_live_sink_preserves_plain_warning_origin_and_source(bound):
    """The warnings.warn interface preserves category, source, and caller location."""
    from rfx.errors import AccuracyWarning
    from rfx.preflight import _live

    sink = _live.for_call() if bound else _live
    source = object()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        line = inspect.currentframe().f_lineno + 1
        sink.warn('plain accuracy advisory', AccuracyWarning, 1, source)
    warning, = caught
    assert warning.category is AccuracyWarning
    assert str(warning.message) == 'plain accuracy advisory'
    assert Path(warning.filename) == Path(__file__)
    assert warning.lineno == line
    assert warning.source is source


def delivery_sites(root=ROOT):
    """Count emitters and sink handoffs by file and enclosing qualified function.

    Non-preflight module emitters are also counted so a new warn(issue) cannot
    escape by receiving its carrier through an argument. Imports, callable
    aliases and module rebindings propagate through enclosing lexical scopes.
    Warning references used to construct callbacks count as handoffs.
    """
    found = Counter()
    for path in sorted((root / 'rfx').rglob('*.py')):
        tree = ast.parse(path.read_text())
        owners, scopes, parents = {}, {tree: (None, '<module>')}, {}

        def walk(node, scope=tree, names=()):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = (*names, node.name)
                scopes[node] = (scope, '.'.join(names))
                scope = node
            owners[node] = scope
            for child in ast.iter_child_nodes(node):
                parents[child] = node
                walk(child, scope, names)

        walk(tree)
        bindings = {scope: {} for scope in scopes}

        def bind(scope, name, kinds):
            existing = bindings[scope].setdefault(name, set())
            changed = bool(kinds - existing)
            existing.update(kinds)
            return changed

        def lookup(scope, name):
            kinds = set()
            while scope is not None:
                kinds.update(bindings[scope].get(name, ()))
                scope = scopes[scope][0]
            return kinds

        def kind(node, scope):
            if isinstance(node, ast.Name):
                return lookup(scope, node.id)
            if isinstance(node, ast.Attribute) and node.attr in ('warn', 'warn_explicit'):
                if 'module' in kind(node.value, scope) or isinstance(node.value, ast.Name) and node.value.id == 'warnings':
                    return {'callable'}
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'for_call':
                if 'module' in kind(node.func.value, scope):
                    return {'module'}
            if isinstance(node, ast.IfExp):
                return kind(node.body, scope) | kind(node.orelse, scope)
            return set()

        for node in ast.walk(tree):
            scope = owners[node]
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'warnings':
                        bind(scope, alias.asname or alias.name, {'module'})
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if node.module == 'rfx.preflight' and alias.name == '_live':
                        bind(scope, alias.asname or alias.name, {'module'})
                    elif node.module == 'warnings' and alias.name in ('warn', 'warn_explicit'):
                        bind(scope, alias.asname or alias.name, {'callable'})

        assignments = [node for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign))]
        changed = True
        while changed:
            changed = False
            for node in assignments:
                targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
                for target in targets:
                    if isinstance(target, ast.Name):
                        changed = bind(owners[node], target.id, kind(node.value, owners[node])) or changed

        events = set()
        for node in ast.walk(tree):
            scope = owners[node]
            if isinstance(node, ast.Attribute) and node.attr in ('warn', 'warn_explicit') and kind(node, scope):
                parent = parents.get(node)
                events.add(parent if isinstance(parent, ast.Call) and parent.func is node else node)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and 'callable' in kind(node.func, scope):
                    events.add(node)
                if any('module' in kind(arg, scope)
                       for arg in (*node.args, *(kw.value for kw in node.keywords))):
                    events.add(node)
        for node in events:
            enclosing = owners[node]
            while enclosing is not tree and not isinstance(enclosing, (ast.FunctionDef, ast.AsyncFunctionDef)):
                enclosing = scopes[enclosing][0]
            found[(path.relative_to(root).as_posix(), scopes[enclosing][1])] += 1
    return found


def check_source_inventory(found):
    """New functions and extra emitters in listed functions require explicit rows."""
    expected = Counter()
    for site in SITES.values():
        expected[(site.path, site.function)] += site.count
    for path, function, count, reason in CENSUS_ALLOWANCES:
        assert reason
        expected[(path, function)] += count
    assert found == expected, f'Csites: unlisted={found - expected} missing={expected - found}'


@pytest.fixture(scope='module')
def source_census():
    return delivery_sites()


def test_live_site_source_inventory(source_census):
    check_source_inventory(source_census)


CENSUS_RED_CASES = (
    ('module_level_emitter', 'import warnings\nwarnings.warn("added")\n'),
    ('module_alias_constructor',
     'import warnings as notices\nfrom rfx.preflight._common import PreflightWarning\n'
     'def added():\n    notices.warn(PreflightWarning("added", severity="info"))\n'),
    ('module_hook',
     'import warnings as notices\ndef added(sim):\n    sim._preflight_waveguide_setup(notices)\n'),
    ('argument_carrier',
     'import warnings as notices\ndef added(issue):\n    notices.warn(issue)\n'),
    ('built_sink',
     'import warnings as notices\nfrom types import SimpleNamespace\n'
     'def added():\n    return SimpleNamespace(warn=notices.warn)\n'),
    ('carrier_alias',
     'import warnings as notices\nfrom rfx.preflight._common import PreflightWarning as Finding\n'
     'def added():\n    item = Finding("added", severity="info")\n    notices.warn(item)\n'),
    ('from_import',
     'from warnings import warn\ndef added(issue):\n    warn(issue)\n'),
    ('from_import_alias',
     'from warnings import warn as emit\ndef added(issue):\n    emit(issue)\n'),
    ('rebound_module_emitter',
     'import warnings\nW = warnings\ndef added(issue):\n    W.warn(issue)\n'),
    ('rebound_module_hook',
     'import warnings\nW = warnings\ndef added(sim):\n    sim._preflight_waveguide_setup(W)\n'),
)


@pytest.mark.parametrize('name,source', CENSUS_RED_CASES, ids=[row[0] for row in CENSUS_RED_CASES])
def test_source_inventory_rejects_an_added_live_site(tmp_path, source_census, name, source):
    package = tmp_path / 'rfx'
    package.mkdir()
    (package / 'added.py').write_text(source)
    with pytest.raises(AssertionError, match='Csites: unlisted='):
        check_source_inventory(source_census + delivery_sites(tmp_path))
    print(f'CENSUS red case={name} check_source_inventory', file=sys.stderr)


def test_source_inventory_rejects_extra_emitter_in_listed_function(tmp_path, source_census):
    package = tmp_path / 'rfx' / 'preflight'
    package.mkdir(parents=True)
    (package / '_impl.py').write_text(
        'import warnings\ndef run_preflight_gate(issue):\n'
        '    warnings.warn(issue)\n    warnings.warn(issue)\n')
    original = Counter({('rfx/preflight/_impl.py', 'run_preflight_gate'): 1})
    with pytest.raises(AssertionError, match='Csites: unlisted='):
        check_source_inventory(source_census - original + delivery_sites(tmp_path))
    print('CENSUS red case=extra_emitter_in_listed_function check_source_inventory', file=sys.stderr)


def test_source_inventory_ignores_blank_line_in_listed_file(tmp_path, source_census):
    package = tmp_path / 'rfx'
    package.mkdir()
    (package / 'harminv.py').write_text('\n' + (ROOT / 'rfx/harminv.py').read_text())
    retained = Counter({key: count for key, count in source_census.items() if key[0] != 'rfx/harminv.py'})
    check_source_inventory(retained + delivery_sites(tmp_path))
    print('CENSUS green case=blank_line_in_listed_file check_source_inventory', file=sys.stderr)


CENSUS_ALLOWANCES = (
    ('rfx/api/_preflight.py', '_PreflightMixin.preflight_sparameters', 2, 'collecting preflight_sparameters at :512,:533; config hub under _impl.py:85'),
    ('rfx/api/_preflight.py', '_PreflightMixin._validate_simulation_config', 1, 'collecting preflight_sparameters at :512,:533; config hub under _impl.py:85'),
    ('rfx/batch.py', 'run_batch_with_manifest', 1, 'non-preflight runtime warning'),
    ('rfx/model/coax.py', 'stamp_check_findings', 1, 'sheet findings collected at :57'),
    ('rfx/model/realization_verdict.py', 'replay_legacy_findings', 1, 'legacy replay uses the collecting reader sink'),
    ('rfx/model/thin_conductors.py', 'warn_dc_films', 1, 'film findings collected at :501'),
    ('rfx/preflight/_impl.py', '_preflight_impl_body', 4, 'warn_dc_films, warn_wall_staircase, preflight_drive_band and preflight_line_side_absorber collected at :91'),
    ('rfx/topology.py', '_name_partly_metal_cells', 1, 'a warning on the returned design, after the solves'),
    ('rfx/measurement/rcs_settling.py', 'warn_unsettled', 1, 'a warning on the returned cross section, after the solve'),
    ('rfx/preflight/mesh.py', '_warn_small_curved_body', 1, 'mesh checks collected by _impl.py:85'),
    ('rfx/preflight/_mesh_import.py', 'warn_lost_mesh_features', 1, 'mesh checks collected by _impl.py:85'),
    ('rfx/preflight/negative_permittivity.py', 'warn_curved_negative_permittivity', 1, 'mesh checks collected by _impl.py:85'),
    ('rfx/preflight/mesh.py', '_validate_mesh_quality', 7, 'mesh checks collected by _impl.py:85'),
    ('rfx/preflight/mesh.py', '_check_numerical_dispersion', 1, 'mesh checks collected by _impl.py:85'),
    ('rfx/preflight/mesh.py', '_validate_thin_metal_on_nu_mesh', 1, 'mesh checks collected by _impl.py:85'),
    ('rfx/preflight/msl.py', '_check_msl_port_geometry', 17, 'MSL checks collected by _impl.py:85'),
    ('rfx/preflight/ports.py', '_check_coax_declared_short', 1, 'coax declared-short check; findings go through the single delivery'),
    ('rfx/preflight/realization.py', '_CampaignStaticsContext._emit_assembly_warnings', 1, 'deferred assembly replay remains inside _impl.py:85 collection'),
    ('rfx/preflight/ntff.py', '_warn_cell_cut', 1, 'NTFF checks collected by _impl.py:85'),
    ('rfx/preflight/ntff.py', '_validate_ntff_inverse_design', 2, 'NTFF checks collected by _impl.py:85'),
    ('rfx/preflight/ntff.py', '_validate_ntff_small_ground_plane', 1, 'NTFF checks collected by _impl.py:85'),
    ('rfx/preflight/ntff.py', '_warn_ntff_body_outside', 1, 'NTFF checks collected by _impl.py:85'),
    ('rfx/preflight/waveguide.py', 'resolve_preflight_port_configs', 1, 'config checks collected by _impl.py:85'),
    ('rfx/preflight/waveguide.py', '_check_waveguide_port_aperture_snap', 2, 'config checks collected by _impl.py:85'),
    ('rfx/preflight/waveguide.py', '_emit_waveguide_port_cutoff_findings', 4, 'config checks collected by _impl.py:85'),
    ('rfx/sparams/coax.py', 'compute_coax_msl_transition', 2, 'sheet findings collected at :1256 before the gate'),
    ('rfx/_design_route.py', 'DesignRoute.solve', 1, 'gives the warnings of a design box run on to the caller'),
    ('rfx/_edge_floor.py', 'build_with_floor', 1, 'ConfigurationWarning for a displaced sheet edge during mesh construction'),
    ('rfx/_host_limits.py', 'check_map_count', 1, 'non-preflight runtime warning'),
    ('rfx/_minimize.py', '_RecordingMMA.tell', 1, 'non-preflight runtime warning'),
    ('rfx/_minimize.py', 'minimize', 1, 'non-preflight runtime warning'),
    ('rfx/_moved_names.py', 'resolve_moved', 1, 'non-preflight runtime warning'),
    ('rfx/_runtime_floor.py', 'check', 1, 'non-preflight runtime warning'),
    ('rfx/antenna.py', '_supplied_power', 1, 'non-preflight runtime warning'),
    ('rfx/api/__init__.py', 'Simulation.add_refinement', 1, 'non-preflight runtime warning'),
    ('rfx/api/__init__.py', 'Simulation.add_source', 1, 'non-preflight runtime warning'),
    ('rfx/api/__init__.py', 'Simulation.add_port', 1, 'non-preflight runtime warning'),
    ('rfx/api/__init__.py', 'Simulation.add_lumped_rlc', 1, 'non-preflight runtime warning'),
    ('rfx/api/_ad_memory.py', '_AdMemoryMixin.ad_memory_preflight', 1, 'non-preflight runtime warning'),
    ('rfx/api/_execute.py', '_ExecuteMixin._warn_decay_param_sanity', 2, 'non-preflight runtime warning'),
    ('rfx/api/_execute.py', '_ExecuteMixin._refuse_unsupported_run_kwargs', 1, 'non-preflight runtime warning'),
    ('rfx/api/_execute.py', '_ExecuteMixin.forward', 1, 'non-preflight runtime warning'),
    ('rfx/api/_mesh.py', '_MeshMixin._resolve_mesh', 2, 'non-preflight runtime warning'),
    ('rfx/api/_record_memory.py', '_deliver', 1, 'non-preflight runtime warning'),
    ('rfx/api/_spec.py', '_warn_if_nonfinite_result', 1, 'non-preflight runtime warning'),
    ('rfx/api/_spec.py', 'Result.find_resonances', 1, 'non-preflight runtime warning'),
    ('rfx/api/_spec.py', 'Result.assert_finite', 1, 'non-preflight runtime warning'),
    ('rfx/auto_config.py', '_configure', 1, 'non-preflight runtime warning'),
    ('rfx/auto_config.py', 'simulation_auto', 2, 'non-preflight runtime warning'),
    ('rfx/boundaries/features.py', '_warn_caller', 2, 'non-preflight runtime warning'),
    ('rfx/boundaries/tfsf.py', 'check_arrays', 1, 'non-preflight runtime warning'),
    ('rfx/config/loader.py', '_name_default_thickness', 1, 'non-preflight runtime warning'),
    ('rfx/core/jax_utils.py', 'compile_time_switch', 1, 'non-preflight runtime warning'),
    ('rfx/floquet.py', 'warn_unread_analysis', 1, 'non-preflight runtime warning'),
    ('rfx/geometry/_pole_keying.py', '_pole_key', 1, 'non-preflight runtime warning'),
    ('rfx/geometry/conformal.py', 'warn_conformal_model', 1, 'non-preflight runtime warning'),
    ('rfx/geometry/rasterize_grid.py', 'coords_from_nonuniform_grid', 1, 'non-preflight runtime warning'),
    ('rfx/geometry/smoothing.py', 'warn_unextendable_shapes', 3, 'non-preflight runtime warning'),
    ('rfx/geometry/smoothing.py', 'warn_curved_high_contrast', 2, 'non-preflight runtime warning'),
    ('rfx/grid.py', '_periodic_resolution', 1, 'non-preflight runtime warning'),
    ('rfx/harminv.py', 'matrix_pencil_from_probe', 1, 'non-preflight runtime warning'),
    ('rfx/harminv.py', 'harminv', 1, 'non-preflight runtime warning'),
    ('rfx/harminv.py', 'harminv_from_probe', 1, 'non-preflight runtime warning'),
    ('rfx/harminv.py', 'harminv_record_duration', 1, 'non-preflight runtime warning'),
    ('rfx/differentiable_material_fit.py', 'differentiable_material_fit', 1, 'non-preflight runtime warning'),
    ('rfx/material_fit.py', '_warn_fit_bounds', 1, 'non-preflight runtime warning'),
    ('rfx/materials/thin_conductor.py', 'warn_sheet_planes_inside_dielectric', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/coax_records.py', 'solve_two_port_from_wave_amplitudes', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/coverage.py', 'warn_uncovered', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/coverage.py', 'warn_windowed_flux', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/decay.py', 'warn_unused_decay_monitor', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/decay.py', 'finish_decay', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/decay.py', 'warn_dc_floor', 3, 'non-preflight runtime warning'),
    ('rfx/measurement/decay.py', 'static_remnant_advisory', 2, 'non-preflight runtime warning'),
    ('rfx/measurement/declared.py', 'package_declared_measurements', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/identification.py', 'resolve_identification_probes', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/msl_planes.py', 'warn_msl_line_materials', 2, 'non-preflight runtime warning'),
    ('rfx/measurement/probes.py', '_warn_if_flux_subnormal_flush', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/settling.py', '_warn_growing_probes', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/settling.py', 'warn_postrun_energy_witness', 3, 'non-preflight runtime warning'),
    ('rfx/measurement/settling.py', 'attach_run_settling_witness', 4, 'non-preflight runtime warning'),
    ('rfx/measurement/wire_line.py', '_tell', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_msl_wave_split_unreliable', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_msl_beta_scan_railed', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_resolve_msl_auto_offsets', 2, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_if_sigma_max_excess', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_if_passivity_projected', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_if_nonpassive_smatrix', 3, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_ntff_box_dropped', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/sparam_advisories.py', '_warn_thin_absorber_vs_guide_wavelength', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/waveguide_power.py', 'warn_other_modes', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/waveguide_power.py', 'warn_power_waves.emit', 1, 'non-preflight runtime warning'),
    ('rfx/measurement/waveguide_power.py', 'warn_power_waves', 1, 'non-preflight runtime warning'),
    ('rfx/mesh_edges.py', '_rule_profiles', 1, 'ConfigurationWarning for sheet normal cells that differ from the given one'),
    ('rfx/mesh_edges.py', 'edge_aware_profiles', 2, 'ConfigurationWarning for a coincident face with and without a cell floor'),
    ('rfx/microstrip.py', 'microstrip_width', 1, 'non-preflight runtime warning'),
    ('rfx/model/conductors.py', 'release_port_occupancy', 1, 'non-preflight runtime warning'),
    ('rfx/model/dispersive_poles.py', '_report_pole_underflow', 1, 'non-preflight runtime warning'),
    ('rfx/model/graded_admission.py', 'admit_distributed_grading', 1, 'non-preflight runtime warning'),
    ('rfx/model/graded_admission.py', 'judge_declared_z', 1, 'non-preflight runtime warning'),
    ('rfx/model/graded_admission.py', 'warn_abrupt_grading', 1, 'non-preflight runtime warning'),
    ('rfx/model/graded_grid.py', 'NonUniformGrid.cells', 1, 'non-preflight runtime warning'),
    ('rfx/model/graded_grid.py', '_warn_float32_width_resolution', 1, 'non-preflight runtime warning'),
    ('rfx/model/occupancy.py', 'release_layout_elements', 1, 'non-preflight runtime warning'),
    ('rfx/model/source_admission.py', '_refuse_shorted_lumped_rlc', 1, 'non-preflight runtime warning'),
    ('rfx/model/source_admission.py', 'refuse_frozen_drive_edges', 1, 'non-preflight runtime warning'),
    ('rfx/model/source_admission.py', '_dead_sources', 1, 'non-preflight runtime warning'),
    ('rfx/model/thin_conductors.py', 'admit_thin_conductor', 2, 'non-preflight runtime warning'),
    ('rfx/optimize.py', '_jit_with_fallback.evaluate', 1, 'non-preflight runtime warning'),
    ('rfx/optimize.py', '_run_optimizer', 1, 'non-preflight runtime warning'),
    ('rfx/optimize.py', '_warn_held_by_floor', 1, 'non-preflight runtime warning'),
    ('rfx/optimizers.py', '_mma_subproblem', 2, 'non-preflight runtime warning'),
    ('rfx/optimizers.py', '_GCMMA.tell', 1, 'non-preflight runtime warning'),
    ('rfx/probes/flux_region.py', 'resolve_flux_region', 1, 'non-preflight runtime warning'),
    ('rfx/probes/refplane.py', '_judge_plane_line', 1, 'non-preflight runtime warning'),
    ('rfx/probes/refplane.py', '_judge_planes_apart', 1, 'non-preflight runtime warning'),
    ('rfx/resumable/storage.py', 'save_segment', 1, 'RuntimeWarning when obsolete payload cleanup fails after manifest commit'),
    ('rfx/ringdown/__init__.py', 'RingdownReport._warn_failed_witnesses', 1, 'non-preflight runtime warning'),
    ('rfx/ringdown/__init__.py', 'RingdownRun._finish', 1, 'non-preflight runtime warning'),
    ('rfx/ringdown/_jax.py', '_first_order_only_jvp', 1, 'non-preflight runtime warning'),
    ('rfx/ringdown/_probe_channels.py', 'finish_probe_run', 1, 'non-preflight runtime warning'),
    ('rfx/runners/_admission.py', '_warn_implicit_s', 1, 'non-preflight runtime warning'),
    ('rfx/runners/_distributed_nu_execute.py', 'execute_from_materials', 1, 'non-preflight runtime warning'),
    ('rfx/runners/_smoothing_admission.py', 'warn_kottke_pec_volume', 1, 'non-preflight runtime warning'),
    ('rfx/runners/nonuniform.py', '_nu_flux_tangential_bounds', 1, 'non-preflight runtime warning'),
    ('rfx/runners/nonuniform.py', 'run_nonuniform_path', 1, 'non-preflight runtime warning'),
    ('rfx/runners/subgridded.py', '_run_subgridded_once', 1, 'non-preflight runtime warning'),
    ('rfx/sources/tfsf_discrete_plane_wave.py', 'warn_bloch_cutoff', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_coax_msl_stages.py', '_prepare_coax_msl_ladder', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_mixed_checks.py', '_warn_refused_mixed_entries', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_mixed_checks.py', '_warn_partial_nonpassive', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_mixed_checks.py', '_warn_dependent_msl_drives', 2, 'non-preflight runtime warning'),
    ('rfx/sparams/_mixed_stages.py', '_check_mixed_ladder', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_mixed_stages.py', '_fit_mixed_impedance', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_msl_stages.py', '_check_msl_extraction', 2, 'non-preflight runtime warning'),
    ('rfx/sparams/_port_reference.py', 'warn_line_reference_mismatch', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/_settling_warning.py', '_warn_if_ringdown_truncated', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/coax.py', 'compute_coax_msl_transition', 3, 'non-preflight runtime warning'),
    ('rfx/sparams/dispatch.py', '_resolve_method_argument', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/dispatch.py', 'compute_s_matrix', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/mixed.py', 'compute_mixed_s_matrix', 3, 'non-preflight runtime warning'),
    ('rfx/sparams/msl.py', '_assemble_msl_plane_records', 2, 'non-preflight runtime warning'),
    ('rfx/sparams/passivity_warning.py', 'warn_if_singular_value_exceeds_one', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/passivity_warning.py', 'warn_if_nonpassive_lumped_s11', 1, 'non-preflight runtime warning'),
    ('rfx/sparams/waveguide.py', 'compute_waveguide_s_matrix', 2, 'non-preflight runtime warning'),
    ('rfx/stepping/slab_setup.py', '_material_host_device', 1, 'non-preflight runtime warning'),
    ('rfx/subgridding/_notice.py', 'warn_experimental', 1, 'non-preflight runtime warning'),
    ('rfx/topology.py', 'topology_optimize', 1, 'non-preflight runtime warning'),
    ('rfx/visualize.py', '_warn_if_refined', 1, 'non-preflight runtime warning'),
    ('rfx/vmap_sweep.py', 'vmap_material_sweep', 2, 'non-preflight runtime warning'),
    ('rfx/vmap_sweep.py', 'vmap_material_sweep.rebuild_conductors', 1, 'non-preflight runtime warning'),
    ('rfx/preflight/_live.py', 'warn', 1, 'shared live-delivery policy'),
)
