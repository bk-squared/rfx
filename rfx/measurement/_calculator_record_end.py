"""Calculator records adapt physical sampling plans to the common judgement."""
from types import SimpleNamespace
import numpy as np


def calculator_record_request(result, grid, n_steps, *, sources, mag_sources,
                              owner, channels, probes, planes, groups, freqs,
                              freq_max, materials, msl_nodes=()):
    """Retain records until the extractor supplies its actual delivery mask."""
    from rfx.measurement.record_end import applied_table_adapter, echo_delay_bound, _cell_center
    stage = applied_table_adapter(SimpleNamespace(grid=grid), n_record=n_steps,
                                  sources=sources, mag_sources=mag_sources)
    rows = {}
    for name, samples in channels:
        nodes = ()
        if name.startswith('coax/plane'):
            index = int(name.split('plane')[1].split('/')[0])
            nodes = owner.channels[index].nodes
        elif name.startswith('msl/plane'):
            index = int(name.split('plane')[1].split('/')[0])
            nodes = msl_nodes[index]
        elif name.startswith('probe'):
            nodes = (probes[int(name[5:])],)
        points = tuple(tuple(_cell_center(grid, a, getattr(node, b))
                             for a, b in zip('xyz', 'ijk')) for node in nodes)
        rows[name] = dict(samples=samples, points=points)
    return {'_calculator_record_request': (stage, rows, groups, np.asarray(freqs), freq_max,
            echo_delay_bound(grid, materials=materials, freqs=freqs))}


def finish_calculator_records(s, details, reader):
    """Only the shared builder judges calculator bins, after S extraction."""
    from rfx.measurement.record_end import judge_record_end, apply_record_end_witness, warn_record_end_runs
    from rfx.sparams._tail_witness import _IDENTIFICATION
    judgements, completed = [], []
    for drive, detail in enumerate(details):
        request = detail.get('_calculator_record_request')
        if request is None:
            completed.append(detail)
            continue
        stage, rows, groups, freqs, freq_max, bound = request
        quantities = {f'S[{receive},{drive}]': dict(
            freqs=freqs, delivered=~np.isnan(np.asarray(s[receive, drive])),
            records=tuple(rows), scale_groups=groups, freq_max=freq_max, echo_bound=bound)
            for receive in range(s.shape[0])}
        judgement = judge_record_end(stage, quantities, rows, identification=_IDENTIFICATION,
                                     n_record=stage.n_record)
        judgements.append(judgement)
        completed.append(apply_record_end_witness({}, judgement))
    warn_record_end_runs(judgements, reader)
    return np.asarray([row.get('db') if row.get('db') is not None else np.nan for row in completed]), completed
