"""Temporarily restore each coax defect, run its non-slow contract, and restore bytes."""
from pathlib import Path
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LINE = 'rfx/model/coax_line.py'
RULE = 'rfx/model/coax_planes.py'
SHIELD = 'rfx/model/coax_shield.py'
PIN = 'rfx/model/coax_port.py'
CALC = 'rfx/sparams/_coax_calculator_layout.py'
ENTRIES = 'rfx/sparams/coax.py'
RECORDS = 'rfx/measurement/coax_records.py'
CASES = [
    ('a-short-refusal', LINE, [('if shortfall > 0:', 'if False:')]),
    ('a-propagation-guard', RECORDS, [
        ('safe_h = jnp.where(prop_ok, h, 0.0 + 0j)', 'prop_ok = jnp.asarray(True)\n    safe_h = h'),
        ('safe_h = np.where(prop_ok, h, 0.0 + 0j)', 'prop_ok = True\n    safe_h = h')]),
    ('a-cap-stamping', LINE, [('if end.shielded:', 'if False:')]),
    ('b1-legacy-planes', LINE, [('rule.start_cells + rule.spacing_cells * k', '8 + 4 * k')]),
    ('b2-te21-rate', RULE, [('TE21_RATE_FACTOR = 0.9313', 'TE21_RATE_FACTOR = 1.0')]),
    ('b2-clearance-ca', RULE, [('clearance = max(ca, cb)', 'clearance = ca')]),
    ('b2-skip-all-bin-fallback', RULE, [('if checked.max() <= threshold:', 'if True:')]),
    ('b3-line-float-gap', LINE, [('gap = coax_shield_gap_cells(port.outer_radius, dz)',
        'gap = coax_shield_gap_cells(port.outer_radius, dz)\n    gap = max(2, int(np.ceil(float(port.outer_radius) / dz)))')]),
    ('b3-line-float-source', LINE, [('source = coax_source_node(far, port.face, grid.pad_z_lo, setback=setback)',
        'source = coax_source_node(far, port.face, grid.pad_z_lo, setback=setback)\n    nominal = ref + distance - 3\n    old = int(round(((nominal - grid.pad_z_lo) * dz - dz / 2) / float(np.asarray(grid.cells(2))[0]))) + grid.pad_z_lo\n    source = ref + direction * (old - ref) - direction * setback')]),
    ('b3-shield-float-gap', SHIELD, [('gap = coax_shield_gap_cells(outer_radius, grid.dx)',
        'gap = coax_shield_gap_cells(outer_radius, grid.dx)\n    gap = max(2, int(np.ceil(float(outer_radius) / float(grid.dx))))')]),
    ('b3-pin-float-round', PIN, [('coax_pin_cells(port.pin_length, grid.dx)', 'int(round(float(port.pin_length) / float(grid.dx)))')]),
    ('b3-calculator-float-source', CALC, [('source = coax_source_node(cap, face, grid.pad_z_lo, setback=setback)',
        'source = coax_source_node(cap, face, grid.pad_z_lo, setback=setback)\n    dz = float(grid.dx)\n    n = cap - 3 - grid.pad_z_lo if face == "top" else cap + 3 - grid.pad_z_lo\n    old = int(round((n * dz + (-1 if face == "top" else 1) * dz / 2) / float(np.asarray(grid.cells(2))[0])))\n    source = grid.pad_z_lo + old + (-setback if face == "top" else setback)')]),
    ('b4-reflection-unshielded', ENTRIES, [('R_feed, src_port, shielded=True)', 'R_feed, src_port, shielded=False)')]),
    ('b4-two-top-unshielded', ENTRIES, [('R_feed, src_port_top, shielded=True)', 'R_feed, src_port_top, shielded=False)')]),
    ('b4-two-bottom-unshielded', ENTRIES, [('R_feed, src_port_bot, shielded=True)', 'R_feed, src_port_bot, shielded=False)')]),
    ('b4-transition-unshielded', ENTRIES, [('r_feed, src_port, shielded=True)', 'r_feed, src_port, shielded=False)')]),
    ('b5-remove-propagation-check', RECORDS, [
        ('(jnp.abs(jnp.real(h)) <= 1.0)', 'jnp.asarray(True)'),
        ('(abs(np.real(h)) <= 1.0)', 'True')]),
    ('b5-unmask-reflection', RECORDS, [
        ('inc_ok = prop_ok & (jnp.abs(v_inc) > 0.0)', 'inc_ok = jnp.abs(v_inc) > 0.0'),
        ('reflection = np.where(prop_ok and abs(v_inc) > 0.0,', 'reflection = np.where(abs(v_inc) > 0.0,')]),
    ('b5-unmask-forward', RECORDS, [
        ('jnp.where(prop_ok, v_inc, jnp.nan + 1j * jnp.nan)', 'v_inc'),
        ('np.where(prop_ok, v_inc, complex(np.nan, np.nan))', 'v_inc')]),
    ('b5-unmask-backward', RECORDS, [
        ('jnp.where(prop_ok, v_ref, jnp.nan + 1j * jnp.nan)', 'v_ref'),
        ('np.where(prop_ok, v_ref, complex(np.nan, np.nan))', 'v_ref')]),
    ('b6-port-ignore-tolerance', LINE, [('tolerance = port.layout_tolerance', 'tolerance = 1e-2')]),
    ('b6-calculators-ignore-tolerance', CALC, [('dz = float(grid.dx)', 'tolerance = 1e-2\n    dz = float(grid.dx)')]),
    ('b7-port-unshielded', LINE, [('port, shielded=True)', 'port, shielded=False)')]),
]



def test_mutation_table(tmp_path):
    """Run one clean control and every mutation sequentially in an isolated tree.

    Each child is a fresh interpreter. Source bytes are restored before the
    next child, and no spectral pin is selected. The checked-out tree is read
    only; the lane receipt carries every child's summary and failing IDs.
    """
    import os
    import shutil

    scratch = tmp_path / 'coax-mutations'
    scratch.mkdir()
    ignored = shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.pyc')
    for directory in ('rfx', 'tests'):
        shutil.copytree(ROOT / directory, scratch / directory, ignore=ignored)
    for filename in ('conftest.py', 'pyproject.toml'):
        shutil.copy2(ROOT / filename, scratch / filename)
    env = {**os.environ, 'PYTHONPATH': str(scratch), 'PYTHONDONTWRITEBYTECODE': '1'}
    command = [sys.executable, '-m', 'pytest',
        'tests/contracts/test_cause_c20_coax_layout.py', '-m', 'not slow', '-q']
    originals = {path: (ROOT / path).read_bytes() for _, path, _ in CASES}
    rows = []

    def run(name):
        result = subprocess.run(command, cwd=scratch, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        row = dict(mutation=name, returncode=result.returncode,
            failed=re.findall(r'^FAILED (\S+)', result.stdout, re.MULTILINE),
            errors=re.findall(r'^ERROR (\S+)', result.stdout, re.MULTILINE),
            summary=result.stdout.strip().splitlines()[-1])
        (tmp_path / (name + '.log')).write_text(result.stdout)
        rows.append(row)
        print('C20_MUTATION ' + json.dumps(row), flush=True)
        return row

    control = run('control')
    assert control['returncode'] == 0, (tmp_path / 'control.log').read_text()
    for name, path, edits in CASES:
        target = scratch / path
        original = originals[path]
        mutated = original.decode()
        for old, new in edits:
            assert mutated.count(old) == 1, (name, old, mutated.count(old))
            mutated = mutated.replace(old, new, 1)
        try:
            target.write_text(mutated)
            run(name)
        finally:
            target.write_bytes(original)
        assert target.read_bytes() == original
    assert all((ROOT / path).read_bytes() == original
               for path, original in originals.items())
    (tmp_path / 'mutation-results.json').write_text(json.dumps(rows, indent=2) + '\n')
    assert all(row['returncode'] == 1 and row['failed'] and not row['errors']
               for row in rows[1:]), rows
