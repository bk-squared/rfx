"""The matrix's comparison and generation must remain live."""
import numpy as np
import pytest


@pytest.mark.parametrize('kind', ('step', 'accumulated'))
def test_small_leaf_five_percent_change_is_not_hidden_by_large_leaf(kind):
    from .execution import _tree
    a = dict(large=np.array([1.]), small=np.array([1e-8]))
    b = dict(large=np.array([1.]), small=np.array([1.05e-8]))
    report = dict(failures=[], measurements=[])
    _tree(a, b, 'record', kind, report)
    assert len(report['failures']) == 1
    assert report['failures'][0].startswith('record.small:')
    small = next(m for m in report['measurements'] if m['record'] == 'record.small')
    assert small['peak'] == 1.05e-8
    assert small['difference'] > small['bar']


def test_pr_subset_includes_every_cause_and_main_path_refusal():
    from .test_matrix import CELLS, FINDINGS, PR_SUBSET
    causes = {e['cause'] for groups in FINDINGS.values() for entries in groups.values() for e in entries}
    selected_causes = {e['cause'] for identity, groups in FINDINGS.items() if identity in PR_SUBSET
                       for entries in groups.values() for e in entries}
    assert causes <= selected_causes
    assert all(c.steps == 12 for c in CELLS if c.equivalence and c.id in PR_SUBSET and c.id in FINDINGS)
    from .generation import PR_FINDING_CHOICES, PR_REFUSAL_LANES
    assert {c.id for c in CELLS if not c.equivalence and c.refused in PR_REFUSAL_LANES} <= PR_SUBSET
    witnesses = set(PR_FINDING_CHOICES.values())
    assert all(c.id in witnesses for c in CELLS
               if not c.equivalence and c.refused not in PR_REFUSAL_LANES and c.id in PR_SUBSET)


@pytest.mark.parametrize('full', (None, '0', '1'))
def test_full_matrix_requires_explicit_opt_in(monkeypatch, full):
    from types import SimpleNamespace
    from .conftest import pytest_collection_modifyitems
    if full is None:
        monkeypatch.delenv('RFX_S0_FULL', raising=False)
    else:
        monkeypatch.setenv('RFX_S0_FULL', full)
    subset = SimpleNamespace(get_closest_marker=lambda name: None)
    weekly = SimpleNamespace(get_closest_marker=lambda name: True)
    items = [subset, weekly]
    deselected = []
    config = SimpleNamespace(hook=SimpleNamespace(
        pytest_deselected=lambda items: deselected.extend(items)))
    pytest_collection_modifyitems(config, items)
    assert items == ([subset, weekly] if full == '1' else [subset])
    assert deselected == ([] if full == '1' else [weekly])


def test_assembly_fingerprint_preserves_caller_and_message():
    from pathlib import Path
    from .reporting import fingerprint
    root = Path(__file__).resolve().parents[3]
    message = f'ValueError: classified, but {root}/rfx/runners/_admission.py:804 in _material_guard() passed no pec_sheets/pec_wires collector.'
    expected = message.replace(str(root) + '/', '')
    assert fingerprint(message) == expected
    assert fingerprint(message.replace(':804', ':805')) != expected


def test_shared_cause_does_not_accept_another_cells_fingerprint():
    from .reporting import KnownFinding, assert_record, expand_findings, expectations
    manifest = dict(causes={'assembly': dict(fingerprints={'sheet': dict(value='ValueError: sheet', cells=['a']),
                      'wire': dict(value='ValueError: wire', cells=['b'])}, witnesses={})},
        cells={'a': {'refusal': ['assembly']}, 'b': {'refusal': ['assembly']}})
    findings = expand_findings(manifest)
    known, witnesses, _ = expectations(findings['a']['refusal'])
    with pytest.raises(KnownFinding):
        assert_record(dict(failures=['ValueError: sheet'], measurements=[]), 'refusal', known, witnesses)
    with pytest.raises(RuntimeError, match='ValueError: wire'):
        assert_record(dict(failures=['ValueError: wire'], measurements=[]), 'refusal', known, witnesses)


def test_a_known_finding_that_stopped_occurring_fails_even_beside_another():
    """A numeric finding is listed by its fingerprint, not by its measured text."""
    from .reporting import KnownFinding, assert_record
    known = ['s_params: shape differs: (2,) vs (1, 1, 2)', 'lumped_port_sparams: record missing on B']
    both = dict(failures=list(known), measurements=[])
    with pytest.raises(KnownFinding):
        assert_record(both, 'port_dft', known)
    one_fixed = dict(failures=known[:1], measurements=[])
    with pytest.raises(RuntimeError, match='no longer occurs.*\\n.*lumped_port_sparams'):
        assert_record(one_fixed, 'port_dft', known)
    numeric = dict(failures=['time_series: relative diff 0.25 > 0.0001'], measurements=[])
    with pytest.raises(KnownFinding):
        assert_record(numeric, 'probes', ['time_series: numeric'])
