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


def main():
    """Run at most three immutable mutation snapshots and collect every receipt."""
    import argparse
    import tempfile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--cpu',type=int,default=4)
    parser.add_argument('--mem',type=int,default=7)
    parser.add_argument('--output',type=Path,default=Path(tempfile.gettempdir())/'coax-layout-mutations')
    args=parser.parse_args()
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    receipts=output/'mutation-jobs.json'
    labrun=str(Path.home()/'bin/labrun')
    remi=str(Path.home()/'bin/remi')
    rows=json.loads(receipts.read_text()) if receipts.exists() else []

    def save():
        receipts.write_text(json.dumps(rows,indent=2)+'\n')

    def collect(row):
        waited=subprocess.run([remi,'wait',row['job']],cwd=ROOT)
        if waited.returncode:
            print('WAIT',row['job'],waited.returncode,flush=True)
        result=subprocess.run([labrun,'--collect',row['job']],cwd=ROOT,text=True,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (output/(row['mutation']+'.log')).write_text(result.stdout)
        row.update(returncode=result.returncode,
            failed=re.findall(r'^FAILED (\S+)',result.stdout,re.MULTILINE))
        save()
        print('MUTATION',json.dumps(row),flush=True)
        if result.returncode and not row['failed']:
            raise RuntimeError(f"{row['mutation']}: no failing test ID; inspect the lane receipt")

    if not args.collect:
        submitted={row['mutation'] for row in rows}
        for name,path,edits in CASES:
            if name in submitted:
                continue
            pending=[row for row in rows if 'returncode' not in row]
            if len(pending)>=3:
                collect(pending[0])
            target=ROOT/path
            original=target.read_bytes()
            mutated=original.decode()
            for old,new in edits:
                if mutated.count(old)!=1:
                    raise RuntimeError(f'{name}: expected one anchor, got {mutated.count(old)}: {old}')
                mutated=mutated.replace(old,new,1)
            try:
                target.write_text(mutated)
                result=subprocess.run([labrun,'--submit-only','--cpu',str(args.cpu),'--mem',str(args.mem),
                    '--exact-size','--','python3','-m','pytest',
                    'tests/contracts/test_cause_c20_coax_layout.py','-m','not slow','-q'],
                    cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            finally:
                target.write_bytes(original)
            (output/(name+'-submit.log')).write_text(result.stdout)
            match=re.search(r'^labrun: job=(\S+)',result.stdout,re.MULTILINE)
            if result.returncode or match is None:
                print(result.stdout,flush=True)
                raise RuntimeError(f'{name}: submission failed')
            rows.append(dict(mutation=name,job=match.group(1)))
            save()
            print('SUBMITTED',json.dumps(rows[-1]),flush=True)
    for row in rows:
        if 'returncode' not in row:
            collect(row)
    return 0 if len(rows)==len(CASES) and all(row.get('failed') for row in rows) else 1


if __name__=='__main__':
    raise SystemExit(main())
