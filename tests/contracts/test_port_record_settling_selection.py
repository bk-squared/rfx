"""The result's S read, not record presence, admits a settling record."""
from types import SimpleNamespace

import numpy as np
import pytest

from rfx.api._spec import ForwardResult
from rfx.measurement import PortTimeRecord
from rfx.sparams._record_selection import SReadPorts
from rfx.sparams._record_selection import forward_settling_witness


@pytest.mark.parametrize('reads_s', [False, True])
def test_forward_scores_only_s_read_ports(monkeypatch, reads_s):
    import rfx.sparams._tail_witness as witness
    seen = []

    def score(records, *args, **kwargs):
        seen.extend(records)
        return -42., {'status': 'pass'}

    monkeypatch.setattr(witness, 'port_record_witness', score)
    record = PortTimeRecord('port:0:mode:0', 'lumped', ('V', 'I', 'V_ref'), np.ones((20, 3)))
    result = ForwardResult(time_series=None, dt=1., freqs=np.array([.1]),
                           s_params=np.ones(1) if reads_s else None,
                           sparam_time_records=(record,), sparam_read_ids=SReadPorts(('port:0:mode:0',)))
    db, detail = forward_settling_witness(result)
    assert len(seen) == int(reads_s)
    assert detail['scored_port_record_ids'] == (['port:0:mode:0'] if reads_s else [])
    assert detail['skipped_port_records'] == ([] if reads_s else [
        {'id': 'port:0:mode:0', 'reason': 'S not read'}])
    assert db == (-42. if reads_s else None)
    assert result.settling_db == db
    assert result.settling_witness == detail


def test_uniform_forward_skips_wire_when_result_reads_lumped_s(monkeypatch):
    import rfx.sparams._tail_witness as witness
    seen = []
    monkeypatch.setattr(witness, 'port_record_witness',
                        lambda records, *a, **k: (seen.extend(records) or -42., {}))
    wire = PortTimeRecord('port:0:mode:0', 'wire', ('V', 'I', 'V_port', 'V_ref'), np.ones((20, 4)))
    lumped = PortTimeRecord('port:1:mode:0', 'lumped', ('V', 'I', 'V_ref'), np.ones((20, 3)))
    result = ForwardResult(time_series=None, dt=1., freqs=np.array([.1]),
                           s_params=np.ones(1), sparam_time_records=(lumped, wire),
                           sparam_read_ids=SReadPorts(('port:1:mode:0',)),
                           wire_port_sparams=((None, None),),
                           lumped_port_sparams=((None, None),))
    _, detail = forward_settling_witness(result)
    assert len(seen) == 1 and seen[0] is lumped
    assert detail['scored_port_record_ids'] == ['port:1:mode:0']
    assert detail['skipped_port_records'] == [
        {'id': 'port:0:mode:0', 'reason': 'S not read'}]


def test_run_does_not_score_record_without_s(monkeypatch):
    from rfx import Simulation
    import rfx.sparams._tail_witness as witness
    sim = Simulation(freq_max=1e9, domain=(.01,)*3, dx=.001)
    monkeypatch.setattr(witness, 'port_record_witness',
                        lambda *a, **k: pytest.fail('S not read'))
    result = SimpleNamespace(s_params=None, time_series=None, dt=1.,
                             sparam_time_records=(PortTimeRecord('port:0:mode:0', 'lumped', ('V', 'I', 'V_ref'), np.ones((20, 3))),))
    db, detail = sim._run_settling_witness(result)
    assert db is None
    assert detail['skipped_port_records'] == [
        {'id': 'port:0:mode:0', 'reason': 'S not read'}]


def _lumped_then_wire(graded):
    import jax.numpy as jnp
    from rfx import Simulation
    sim = Simulation(freq_max=10e9, domain=(.008, .006, .002), dx=.001, boundary='pec',
                     **({'dz_profile': np.array([.0008, .0012])} if graded else {}))
    sim.add_port((.002, .003, 0.), 'ez', impedance=50., waveform=lambda t: jnp.cos(t * 2e10))
    sim.add_port((.006, .003, 0.), 'ez', impedance=50., extent=.002, excite=False)
    return sim


@pytest.mark.parametrize('graded, freqs, read_kinds', [
    (False, np.array([2e9, 4e9]), {'lumped', 'wire'}),
    (True, np.array([2e9, 4e9]), {'lumped', 'wire'}),
    (True, None, set()),
], ids=['uniform-both-S', 'graded-both-S', 'graded-no-S-records-only'])
def test_real_forward_scores_exactly_the_records_behind_its_s(monkeypatch, graded, freqs, read_kinds):
    """Graded S comes from one solve per port, so there the main solve's own records are skipped."""
    import warnings
    import rfx.sparams._tail_witness as witness
    seen, score = [], witness.port_record_witness
    monkeypatch.setattr(witness, 'port_record_witness',
                        lambda records, *a, **k: (seen.extend(records), score(records, *a, **k))[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = _lumped_then_wire(graded).forward(n_steps=60, skip_preflight=True, port_s11_freqs=freqs)
        result.settling_witness
    records = result.sparam_time_records
    assert (result.s_params is not None) == bool(read_kinds) and {r.kind for r in records} == {'lumped', 'wire'}
    expected = {r.id for r in records if r.kind in read_kinds}
    assert {r.id for r in seen} == expected
    judged, per_port = result.settling_witness, graded and bool(read_kinds)
    assert [set(d['scored_port_record_ids']) for d in judged.get('per_drive', ())] == [expected] * 2 * per_port
    main_read = set() if per_port else expected
    assert set(judged['scored_port_record_ids']) == main_read
    assert {s['id'] for s in judged['skipped_port_records']} == {r.id for r in records} - main_read


def test_port_and_probe_transit_use_their_own_positions(monkeypatch):
    import warnings
    import jax.numpy as jnp
    from dataclasses import replace
    from rfx.grid import C0
    import rfx.probes.settling as probe_witness
    import rfx.sparams._tail_witness as port_witness

    seen = {}
    probe_score = probe_witness.probe_record_settling_witness
    port_score = port_witness.port_record_witness

    def score_probe(*args, **kwargs):
        seen["probe"] = kwargs["source_end_index"]
        return probe_score(*args, **kwargs)

    def score_port(*args, **kwargs):
        seen["port"] = args[2]
        return port_score(*args, **kwargs)

    monkeypatch.setattr(probe_witness, "probe_record_settling_witness", score_probe)
    monkeypatch.setattr(port_witness, "port_record_witness", score_port)
    sim = _lumped_then_wire(False)
    sim._ports[0] = replace(sim._ports[0], waveform=lambda t: jnp.where(t < 2e-11, 1., 0.))
    sim.add_probe((.003, .003, 0.), 'ez')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = sim.forward(n_steps=60, skip_preflight=True, port_s11_freqs=np.array([2e9]))
    dt = float(result.dt)
    samples = np.asarray(jnp.arange(60, dtype=jnp.float32) * dt) < 2e-11
    off = int(np.flatnonzero(samples)[-1]) + 1
    probe_end = off + int(np.ceil(.001 / (C0 * dt)))
    port_end = off + int(np.ceil(np.hypot(.004, .002) / (C0 * dt)))
    assert result.settling_probe_source_end_index == probe_end
    assert result.settling_source_end_index == port_end
    result.settling_witness
    assert seen == {"probe": probe_end, "port": port_end}
