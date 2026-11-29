"""Every live preflight delivery preserves the report's severity partition."""

import ast
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
import io
from pathlib import Path
from types import SimpleNamespace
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
    """A literal live-call location, its public route and today's severity source."""

    path: str
    line: int
    entry: str
    reason: str
    code: str | None = None


SITES = {
    'waveguide_graded': Site('rfx/sparams/waveguide.py', 419,
        'compute_waveguide_s_matrix (graded)',
        'rfx/preflight/waveguide.py:1601,1379: info audits delivered through the live sink'),
    'waveguide_uniform': Site('rfx/sparams/waveguide.py', 521,
        'compute_waveguide_s_matrix (uniform)',
        'rfx/preflight/waveguide.py:1601,1379: info audits delivered through the live sink'),
    'gate': Site('rfx/preflight/_impl.py', 306, 'run',
        'rfx/preflight/_impl.py:303: issues.warnings excludes info'),
    'junction': Site('rfx/measurement/sparam_advisories.py', 1074,
        'compute_waveguide_s_matrix (port_reference_sims)',
        'rfx/measurement/sparam_advisories.py:1074: constructor defaults to warning',
        'port_junction_probe_clearance'),
    'wall': Site('rfx/boundaries/features.py', 236, 'grid construction',
        'rfx/boundaries/features.py:238: constructor defaults to warning', 'wall_axis_off_node'),
    'aperture': Site('rfx/model/waveguide_modes.py', 659, 'init_waveguide_port',
        'rfx/model/waveguide_modes.py:665: constructor defaults to warning',
        'waveguide_aperture_size_unchecked'),
    'film_unchecked': Site('rfx/model/thin_conductors.py', 290, 'admit_dc_film',
        'rfx/model/thin_conductors.py:290: constructor defaults to warning', 'dc_film_unchecked'),
    'film_area': Site('rfx/model/thin_conductors.py', 372, 'admit_dc_film',
        'rfx/model/thin_conductors.py:372: literal warning severity', 'dc_film_area'),
    'realization': Site('rfx/model/realization_verdict.py', 384, 'run (model admission)',
        'rfx/model/realization_verdict.py:154: judge forms only warning or error', 'realization'),
    'line_stub': Site('rfx/preflight/line_stub.py', 374, 'require_no_resonant_line_stub',
        'rfx/preflight/line_stub.py:340: diagnostic msl.line_stub_inspection_unavailable is warning',
        'line_stub_inspection_unavailable'),
    'not_judged': Site('rfx/preflight/_not_judged.py', 230, 'not_judged fallback',
        'rfx/preflight/_not_judged.py:231: literal warning severity', 'not_judged_traced'),
}
WAVEGUIDE_ROWS = ('waveguide_uniform', 'waveguide_graded')
INFO_CODES = {
    'mirror': ('port_index_mirror_known_e_plane_offset',),
    'near_cutoff': ('port_index_mirror_known_e_plane_offset',
                    'layout_measured_from_band_low_edge', 'layout_measured_from_band_low_edge'),
}


@dataclass
class Captured:
    """The user's warnings/stdout and raw audit items from the same built planes."""

    caught: list
    output: str
    items: tuple = ()


class ReachedHook(Exception):
    """Stop after the delivery under test, before a field solve."""


def capture_waveguide(name, scene, monkeypatch):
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
                normalize='flux' if name == 'waveguide_graded' else False)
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


def check_site(name, captured, scene=None):
    """C3 forbids info in warnings; Cinfo pins each measured info print exactly once."""
    assert all(getattr(w.message, 'severity', None) != 'info' for w in captured.caught), 'C3: info emitted'
    for item in captured.items:
        if getattr(item, 'severity', None) == 'info':
            assert all(str(item) not in str(w.message) for w in captured.caught), 'C3: info in warning text'
    if name in WAVEGUIDE_ROWS:
        infos = [i for i in captured.items if i.severity == 'info']
        assert tuple(i.code for i in infos) == INFO_CODES[scene], 'Cinfo: measured scene drifted'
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


def test_gate_live_delivery(monkeypatch):
    check_site('gate', capture_gate(monkeypatch))


@pytest.mark.parametrize('name', tuple(n for n in SITES if n not in (*WAVEGUIDE_ROWS, 'gate')))
def test_existing_live_delivery(name, monkeypatch):
    check_site(name, capture_other(name, monkeypatch))


def test_live_sink_severity_partition(capsys):
    """Unknown severities remain warnings and error carriers retain their existing route."""
    from rfx.preflight import _live
    from rfx.preflight._common import PreflightErrorWarning, PreflightReport

    items = (PreflightWarning('advisory', severity='warning'),
             PreflightWarning('future tier', severity='future'),
             PreflightWarning('information', severity='info'),
             PreflightErrorWarning('blocking', severity='error'))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for item in items:
            _live.warn(item)
    assert [w.message for w in caught] == [items[0], items[1], items[3]]
    assert PreflightReport(items).warnings == [items[0], items[1]]
    assert capsys.readouterr().out == '  [PREFLIGHT] information\n'


def delivery_sites(root=ROOT):
    """Census every warnings-module emitter and module-backed sink handoff.

    The census deliberately includes non-preflight warnings: classifying their
    existing locations explicitly makes a new warn(issue) fail even when the
    carrier comes from another function, an argument, or a report iterator.
    Imports are resolved through lexical scopes, including aliases and local
    imports. Audit parameters belong to their caller's sink.
    """
    found = set()
    for path in sorted((root / 'rfx').rglob('*.py')):
        tree = ast.parse(path.read_text())
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

        def scope(node):
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                    return node
            return tree

        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'warnings':
                        aliases.setdefault(scope(node), set()).add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module == 'rfx.preflight':
                for alias in node.names:
                    if alias.name == '_live':
                        aliases.setdefault(scope(node), set()).add(alias.asname or alias.name)

        def visible(node):
            result = set()
            current = scope(node)
            while True:
                result.update(aliases.get(current, ()))
                if current is tree:
                    return result
                current = scope(current)

        relative = str(path.relative_to(root))
        for node in ast.walk(tree):
            module_names = visible(node)
            if isinstance(node, ast.Attribute) and node.attr in ('warn', 'warn_explicit'):
                if isinstance(node.value, ast.Name) and node.value.id in module_names | {'warnings'}:
                    found.add((relative, node.lineno))
            elif isinstance(node, ast.Call):
                if any(isinstance(arg, ast.Name) and arg.id in module_names
                       for arg in (*node.args, *(kw.value for kw in node.keywords))):
                    found.add((relative, node.lineno))
    return found


COLLECTING_SITES = {
    'rfx/api/_preflight.py': ((514, 535, 783), 'collecting preflight_sparameters at :512,:533; config hub under _impl.py:85'),
    'rfx/model/coax.py': ((59,), 'sheet findings collected at :57'),
    'rfx/model/realization_verdict.py': ((431,), 'legacy replay uses the collecting reader sink'),
    'rfx/model/thin_conductors.py': ((508,), 'film findings collected at :501'),
    'rfx/preflight/_impl.py': ((112,), 'warn_dc_films collected at :85'),
    'rfx/preflight/mesh.py': ((165, 220, 263, 295, 311, 346, 378, 450, 513),
                            'mesh checks collected by _impl.py:85'),
    'rfx/preflight/msl.py': ((520, 536, 557, 577, 666, 721, 784, 808, 839, 907, 939, 958,
                            996, 1060, 1088, 1132, 1319), 'MSL checks collected by _impl.py:85'),
    'rfx/preflight/realization.py': ((481,), 'deferred assembly replay remains inside _impl.py:85 collection'),
    'rfx/preflight/ntff.py': ((208, 223, 337), 'NTFF checks collected by _impl.py:85'),
    'rfx/preflight/waveguide.py': ((375, 738, 784, 862, 876, 894, 939),
                                 'config checks collected by _impl.py:85'),
    'rfx/sparams/coax.py': ((1260, 1264), 'sheet findings collected at :1256 before the gate'),
}


def check_source_inventory(found):
    """Every module-backed handoff has a live row or an explicit collecting location."""
    live = {(site.path, site.line) for site in SITES.values()}
    collecting = {(path, line) for path, (lines, _) in COLLECTING_SITES.items() for line in lines}
    runtime = {(path, line) for path, lines in NON_PREFLIGHT_SITES.items() for line in lines}
    expected = live | collecting | runtime | POLICY_SINK
    assert found == expected, f'Csites: unlisted={sorted(found - expected)} missing={sorted(expected - found)}'


def test_live_site_source_inventory():
    check_source_inventory(delivery_sites())


@pytest.mark.parametrize('source', (
    'import warnings as notices\nfrom rfx.preflight._common import PreflightWarning\n'
    'def added():\n    notices.warn(PreflightWarning("added", severity="info"))\n',
    'import warnings as notices\ndef added(sim):\n    sim._preflight_waveguide_setup(notices)\n',
    'import warnings as notices\ndef added(issue):\n    notices.warn(issue)\n',
    'import warnings as notices\nfrom types import SimpleNamespace\n'
    'def added():\n    return SimpleNamespace(warn=notices.warn)\n',
    'import warnings as notices\nfrom rfx.preflight._common import PreflightWarning as Finding\n'
    'def added():\n    item = Finding("added", severity="info")\n    notices.warn(item)\n',
))
def test_source_inventory_rejects_an_added_live_site(tmp_path, source):
    package = tmp_path / 'rfx'
    package.mkdir()
    (package / 'added.py').write_text(source)
    found = delivery_sites() | delivery_sites(tmp_path)
    with pytest.raises(AssertionError, match='Csites: unlisted='):
        check_source_inventory(found)


NON_PREFLIGHT_SITES = {
    'rfx/_host_limits.py': (32,),
    'rfx/_minimize.py': (59, 290),
    'rfx/_moved_names.py': (12,),
    'rfx/_runtime_floor.py': (50,),
    'rfx/api/__init__.py': (470, 648, 1116, 1400),
    'rfx/api/_ad_memory.py': (749,),
    'rfx/api/_execute.py': (330, 343, 499, 1443),
    'rfx/api/_mesh.py': (146, 163),
    'rfx/api/_spec.py': (490, 626, 664),
    'rfx/auto_config.py': (450, 652, 664),
    'rfx/boundaries/features.py': (252, 254),
    'rfx/boundaries/tfsf.py': (275,),
    'rfx/core/jax_utils.py': (73,),
    'rfx/geometry/_pole_keying.py': (73,),
    'rfx/geometry/conformal.py': (74,),
    'rfx/geometry/rasterize_grid.py': (144,),
    'rfx/geometry/smoothing.py': (404, 412, 422, 908, 916),
    'rfx/grid.py': (79,),
    'rfx/harminv.py': (334, 358, 378, 393),
    'rfx/material_fit.py': (181,),
    'rfx/materials/thin_conductor.py': (978,),
    'rfx/measurement/coax_records.py': (865,),
    'rfx/measurement/coverage.py': (120,),
    'rfx/measurement/decay.py': (66, 534, 719, 726, 737, 831, 843),
    'rfx/measurement/declared.py': (50,),
    'rfx/measurement/identification.py': (34,),
    'rfx/measurement/probes.py': (929,),
    'rfx/measurement/settling.py': (140, 162, 179, 315, 324),
    'rfx/measurement/sparam_advisories.py': (33, 74, 511, 532, 604, 649, 885, 941, 958, 1115, 1145, 1247),
    'rfx/measurement/waveguide_power.py': (71, 80),
    'rfx/mesh_edges.py': (614,),
    'rfx/microstrip.py': (178,),
    'rfx/model/conductors.py': (478,),
    'rfx/model/dispersive_poles.py': (325,),
    'rfx/model/graded_admission.py': (76, 121, 224),
    'rfx/model/graded_grid.py': (175, 711),
    'rfx/model/occupancy.py': (395,),
    'rfx/model/source_admission.py': (90, 141, 177),
    'rfx/model/thin_conductors.py': (75, 95),
    'rfx/optimize.py': (122, 223),
    'rfx/optimizers.py': (202, 266, 543),
    'rfx/probes/flux_region.py': (153,),
    'rfx/probes/refplane.py': (540,),
    'rfx/ringdown/__init__.py': (974, 984),
    'rfx/ringdown/_jax.py': (239,),
    'rfx/ringdown/_probe_channels.py': (191, 199),
    'rfx/runners/_admission.py': (1355,),
    'rfx/runners/_distributed_nu_execute.py': (168,),
    'rfx/runners/_smoothing_admission.py': (55,),
    'rfx/runners/nonuniform.py': (234, 1297),
    'rfx/runners/subgridded.py': (582,),
    'rfx/sources/tfsf_discrete_plane_wave.py': (762,),
    'rfx/sparams/_coax_msl_stages.py': (237,),
    'rfx/sparams/_mixed_checks.py': (40, 104),
    'rfx/sparams/_mixed_stages.py': (162, 565),
    'rfx/sparams/_msl_stages.py': (515, 545),
    'rfx/sparams/_port_reference.py': (139,),
    'rfx/sparams/_settling_warning.py': (119,),
    'rfx/sparams/coax.py': (1189, 1267, 1400),
    'rfx/sparams/dispatch.py': (280, 468),
    'rfx/sparams/mixed.py': (406, 418, 559),
    'rfx/sparams/msl.py': (156, 169, 528),
    'rfx/sparams/passivity_warning.py': (62, 117),
    'rfx/sparams/waveguide.py': (297, 401),
    'rfx/stepping/slab_setup.py': (192,),
    'rfx/subgridding/_notice.py': (46,),
    'rfx/topology.py': (539,),
    'rfx/visualize.py': (245,),
    'rfx/vmap_sweep.py': (810, 920),
}
POLICY_SINK = {('rfx/preflight/_live.py', 11)}
