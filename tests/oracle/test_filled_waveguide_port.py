"""Lossless homogeneous WR-90 and dielectric-step scattering oracles (#1994), judged by bars B1-B5 and the group delay."""
import functools
import json
import os
import sys
from pathlib import Path
import numpy as np
import pytest
from tests._electrical_length import ELECTRICAL_LENGTH_FRAC, electrical_length_ratio, transmitting_bins
from tests._filled_waveguide import C0, EPS, measure, build, beta, preflight_findings, assert_preflight_clean, record_steps


def dump(row):
    directory=os.environ.get('FILLED_PORT_OUTPUT')
    if directory:
        path=Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        (path/f"{row['case']}-{row['cells']}-{int(row.get('shift',False))}-{row.get('layers',12)}.json").write_text(json.dumps(row,indent=2))


@pytest.mark.parametrize('case',['O1','O2'])
@pytest.mark.parametrize('cells',[30,45,60])
def test_filled_waveguide_preflight_clean(case,cells):
    sim,freqs=build(case,cells)
    assert_preflight_clean(preflight_findings(sim,freqs,record_steps(cells)))


measured=functools.lru_cache(maxsize=None)(measure)
COMPARATOR=dict(O1='empty_filled_band',O2='empty')
HOMOGENEOUS_FILL_CASE = ('O1',False)
DIELECTRIC_STEP_CASE = ('O2',False)
INWARD_REFERENCE_PLANES_FILL_CASE = ('O1',True)
CASES={'A':HOMOGENEOUS_FILL_CASE,'B':DIELECTRIC_STEP_CASE,'A-shift':INWARD_REFERENCE_PLANES_FILL_CASE}


def passivity_excess(row,*,record_end=True):
    """B1 (form (i)): sum <= 1 + delta + 2s + s^2 per bin, s the record check's per-bin share (pole
    tail plus the known drive beyond the record): a relative error s per entry moves |S11|^2+|S21|^2 by at most 2s + s^2.
    Checked before adoption at a/45 on
    16000, 32000 and 64000 steps against the 64000-step sum, every bin inside.
    record_end=False is the settled form (ii): rounding only.
    The rounding margin is a derived estimate of float32 rounding of the DFT ratio over N steps, rather than a measurement."""
    delta=np.sqrt(row['n_steps'])*2**-24*10
    share=np.zeros(len(row['sum']))
    if record_end:
        for w in row['settling_witness']:
            share=np.maximum(share,np.asarray(w['share_per_bin'],dtype=float))
    return np.array(row['sum'])-1-delta-2*share-share**2


def db(x):
    return 20*np.log10(np.asarray(x,dtype=float))


def cutoff_errors(row):
    """B3: each realized port cutoff against c0/(2 a_r sqrt(eps_r mu_r)), a_r the realized aperture."""
    assert {p['name'] for p in row['ports']}=={'p1','p2'}, f"B3 read no port config the run built: {row['ports']}"
    for p in row['ports']:
        assert np.isclose(p['aperture_cells']*row['dx'],row['realized_a']), f"B3 aperture {p['aperture_cells']} cells against {row['realized_a']} m"
    return [p['f_cutoff']/(C0/(2*row['realized_a']*np.sqrt(p['expected_eps_r']*1.)))-1 for p in row['ports']]


def group_delay(row):
    """v2 item 5: the electrical length between the reference planes against exp(-j beta L) in the fill."""
    f=np.array(row['freqs'])
    s21=np.array([complex(*z) for z in row['s21_complex']])
    length=abs(np.diff(row['planes'])[0])
    return electrical_length_ratio(f,s21,np.exp(-1j*beta(f,EPS,None,discrete=False)*length),transmitting_bins(s21))


def shares(row):
    return [(w['status'],float(np.nanmax(np.asarray(w.get('share_per_bin') or [np.nan],dtype=float))))
            for w in row['settling_witness']]


def log(name,row,empty):
    out=lambda *a: print(f"{name} a/{row['cells']} N={row['n_steps']}",*a,file=sys.stderr)
    out('freqs',row['freqs'])
    out('1-sum case',(1-np.array(row['sum'])).tolist())
    out('1-sum comparator',(1-np.array(empty['sum'])).tolist())
    s11,s21=np.array(row['s11_abs']),np.array(row['s21_abs'])
    if row['case']=='O1':
        out('B2 |S21| dB',db(s21).tolist())
        out('B2 |S11|/(2|S11|_empty)',(s11/(2*np.array(empty['s11_abs']))).tolist())
        out('|S11| case',s11.tolist())
        out('group delay ratio',group_delay(row))
    else:
        out('B2 |S11| dB error',db(s11/np.abs(row['s11_closed'])).tolist())
        out('B2 |S21| dB error',db(s21/np.array(row['s21_closed'])).tolist())
        out('||S11|-|Gamma||',np.abs(s11-np.abs(row['s11_closed'])).tolist())
    out('B3 cutoff error case',cutoff_errors(row),'comparator',cutoff_errors(empty))
    out('B4 witness case',shares(row),'comparator',shares(empty))


def checked(case,cells,*,shift=False,n_steps=None):
    """A case row whose preflight at its own record length is clean and whose reference planes are where they were asked."""
    row=measured(case,cells,shift=shift,n_steps=record_steps(cells) if n_steps is None else n_steps)
    assert_preflight_clean(row['preflight'])
    asked=(.050,.070) if shift else ((row['interface']-.040,row['interface']+.040) if case=='O2' else (.020,.100))
    assert np.all(np.abs(np.asarray(row['planes']) - np.asarray(asked)) <= row['dx'] / 2), "requested reference planes must be within half a cell"
    return row


@functools.lru_cache(maxsize=None)
def rows(name,cells=45):
    case,shift=CASES[name]
    empty,row=measured(COMPARATOR[case],cells,shift=False),checked(case,cells,shift=shift)
    dump(empty);dump(row)
    log(name,row,empty)
    return row,empty


ROWS=[('A','case'),('A','comparator'),('B','case'),('B','comparator'),('A-shift','case')]
@pytest.mark.parametrize('name,role',ROWS)
def test_passivity(name,role):
    row=dict(zip(('case','comparator'),rows(name)))[role]
    excess=passivity_excess(row)
    assert np.all(excess<=0), f'B1 passivity {name} {role}: sum-1-delta per bin {excess.tolist()}'


@pytest.mark.parametrize('name',['A','A-shift'])
def test_filled_magnitude(name):
    """A port on vacuum constants reads its own mismatch |Gamma| = 0.53 at 7.0 GHz and 0.38 at 7.9 GHz in the closed form with the declared aperture."""
    row,empty=rows(name)
    s11,s21=np.array(row['s11_abs']),np.array(row['s21_abs'])
    assert np.all(np.abs(db(s21))<=2), f'B2 |S21| within 2 dB of 1: {db(s21).tolist()}'
    reference=np.array(empty['s11_abs'])
    assert s11.max()<=2*reference.max(), f"B2 largest |S11| of the band at most twice the empty guide's: {s11.tolist()} against {reference.tolist()}"


def test_step_magnitude():
    row,_=rows('B')
    reflection=db(np.array(row['s11_abs'])/np.abs(row['s11_closed']))
    transmission=db(np.array(row['s21_abs'])/np.array(row['s21_closed']))
    assert np.all(np.abs(reflection)<=2), f'B2 |S11| within 2 dB of |Gamma|: {reflection.tolist()}'
    assert np.all(np.abs(transmission)<=2), f'B2 |S21| within 2 dB of T: {transmission.tolist()}'


@pytest.mark.parametrize('name',CASES)
def test_cutoff(name):
    for role,row in zip(('case','comparator'),rows(name)):
        errors=cutoff_errors(row)
        assert np.all(np.abs(errors)<=.01), f'B3 realized cutoff within 1 % ({name} {role}): {errors}'


WR90_MATCHED_S11_FLOOR = 1.201e-3 * 10 ** (2 / 20)
MATCHED_ROWS = {('A', 'case'), ('A', 'comparator'), ('B', 'comparator'), ('A-shift', 'case')}


@pytest.mark.parametrize('name,role',ROWS)
def test_record(name,role):
    """Record-end witness per row; a matched row (exact S11 = 0) keeps the verdict on its transmission entry and a regression bound on its |S11| floor, not an accuracy result. The bound is the filled guide's documented floor (case A, the largest of the four) plus 2 dB; the other matched rows share it."""
    row=dict(zip(('case','comparator'),rows(name)))[role]
    assert len(row['settling_witness'])==2, f"B4 {name} {role}: one witness per drive"
    for w,transmission in zip(row['settling_witness'],('S21','S12')):
        if w['status']=='undetermined':
            print(f"B4 {name} {role}: status {w['status']}, reason {w.get('reason')}",file=sys.stderr)
        assert w['status']!='undetermined', f"B4 cannot judge ({name} {role}): {w.get('reason')}"
        share=np.asarray(w['share_per_bin'],dtype=float)
        if (name,role) in MATCHED_ROWS:
            tails=w['per_record_db']
            assert tails and all(db<=-40. for db in tails.values()) and np.all(share<=1e-2), f"B4 record ({name} {role}): per-record tails {tails}, share {share.tolist()}"
            assert not w.get('echo_bound_refused') and w['status_per_entry'][transmission]=='pass', f"B4 record ({name} {role}) {transmission}: {w['status_per_entry']}, {w.get('echo_bound_reason')}"
        else:
            assert w['status']=='pass' and np.all(share<=1e-2), f"B4 record ({name} {role}): {w['status']}, share {share.tolist()}"
    if (name,role) in MATCHED_ROWS:
        s11=np.asarray(row['s11_abs'],dtype=float)
        assert np.all(s11<=WR90_MATCHED_S11_FLOOR), f"B4 matched {name} {role}: max |S11| {s11.max():.3e} above {WR90_MATCHED_S11_FLOOR:.3e}, a regression bound, not an accuracy result: the filled guide's a/45 floor, the largest of the four matched rows (1.201e-3, measured 2026-12-11), plus 2 dB, a factor 1.26, which at that guide's observed order 1.77 equals a mesh coarsened by 14 %"


@pytest.mark.parametrize('name',['A','A-shift'])
def test_group_delay(name):
    ratio=group_delay(rows(name)[0])
    assert abs(ratio)<=ELECTRICAL_LENGTH_FRAC, f'group delay between the reference planes: ratio {ratio}'


SETTLED_SHARE = 1e-3


def settled_steps(cells):
    return round(128000*cells/45)


def three_mesh(name):
    """Trends are read on settled records: the largest tail share is 1.4e-4 there and 1.8e-3 at record_steps, more
    than the differences the trend of case B compares."""
    case,_=CASES[name]
    return {cells: checked(case,cells,n_steps=settled_steps(cells)) for cells in (30,45,60)}


@pytest.mark.slow
def test_three_mesh_trend_filled():
    s11={cells: np.array(row['s11_abs']) for cells,row in three_mesh('A').items()}
    assert np.all(s11[45]<s11[30]) and np.all(s11[60]<s11[45]), f'B5 case A |S11| falls a/30, a/45, a/60: {[s11[c].tolist() for c in (30,45,60)]}'
    peak={cells: s11[cells].max() for cells in (30,45,60)}
    order=np.log([peak[30]/peak[45], peak[45]/peak[60]])/np.log([45/30, 60/45])
    assert np.all(order>=1.5), f'B5 case A band maximum of the matched floor falls at order 1.5 or more: observed order {order.tolist()} (measured 1.92, 1.87), bound 1.5'


@pytest.mark.slow
def test_three_mesh_trend_step():
    err={cells: np.abs(np.array(row['s11_abs'])-np.abs(row['s11_closed'])) for cells,row in three_mesh('B').items()}
    assert np.all(err[45]<err[30]) and np.all(err[60]<err[45]), f'B5 case B ||S11|-|Gamma|| falls a/30, a/45, a/60: {[err[c].tolist() for c in (30,45,60)]}'


@pytest.mark.slow
@pytest.mark.parametrize('name',['A','B'])
def test_settled_passivity(name):
    """B1 on long records, the weekly run. The case rows are settled and get the rounding margin only. An empty guide
    never settles at this length: its cutoff, 6.55 GHz, lies just below the band, and the ring there keeps 4e-4 of the
    pulse's peak over 42667 steps at a/30, so the comparator rows keep the tail share of form (i). That share must
    itself be judged and small: SETTLED_SHARE lets it add at most 0.2 % of power."""
    case,_=CASES[name]
    for cells in (30,45,60):
        row=checked(case,cells,n_steps=settled_steps(cells))
        empty=measured(COMPARATOR[case],cells,n_steps=round(64000*cells/45))
        for w,transmission in zip(empty['settling_witness'],('S21','S12'),strict=True):
            share=np.asarray(w['share_per_bin'],dtype=float)
            print(f"B1 settled {name} comparator a/{cells} share",share.tolist(),w['status_per_entry'],file=sys.stderr)
            assert w['status']!='undetermined' and w['status_per_entry'][transmission]=='pass' and np.all(share<=SETTLED_SHARE), f"B1 settled {name} comparator a/{cells}: {w['status']}, {w['status_per_entry']}, share {share.tolist()}"
        for role,excess in (('case',passivity_excess(row,record_end=False)),('comparator',passivity_excess(empty))):
            print(f"B1 settled {name} {role} a/{cells} sum-1-margin",excess.tolist(),file=sys.stderr)
            assert np.all(excess<=0), f'B1 settled passivity {name} {role} a/{cells}: {excess.tolist()}'
