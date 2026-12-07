"""Predeclared coax-arrival and closed-box decay-cap gates on the base solver."""

import math
import sys

import numpy as np
import pytest

from rfx import Box, Simulation
from tests.unit.runners.test_vector_pad_paths import _coax_scene

C0 = 299792458.0
DECAY_THRESHOLD = 1e-3


class _AtStepper(Exception):
    """Carry the realized operands without advancing the time step."""

    def __init__(self, product, args, kwargs):
        self.product, self.args, self.kwargs = product, args, kwargs


def _capture(monkeypatch, sim, **request):
    """Read exactly the product and drive tables handed to advance()."""
    from rfx.stepping import prepared

    def capture(product, stepper, *args, **kwargs):
        raise _AtStepper(product, args, kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(prepared, 'advance', capture)
        with pytest.raises(_AtStepper) as caught:
            sim.run(skip_preflight=True, **request)
    return caught.value


def _centres(grid, entries):
    """Cell centres of the uniform realized index triples."""
    widths = {a: float(getattr(grid, 'd' + a, grid.dx)) for a in 'xyz'}
    return np.array([[float(grid.node_of(a, int(i))) + widths[a] / 2
                      for a, i in zip('xyz', (e.i, e.j, e.k))] for e in entries])


@pytest.mark.parametrize('n_record', [60, 300])
def test_p1_coax_arrival(n_record, monkeypatch):
    """Every scored voltage plane has predeclared arrival in (60, 300]."""
    call = _capture(monkeypatch, _coax_scene(), n_steps=n_record, compute_s_params=True)
    grid = call.args[0]
    drives = (*call.kwargs['sources'], *(call.kwargs.get('mag_sources') or ()))
    groups = {}
    for drive in drives:
        magnitude = np.abs(np.asarray(drive.waveform)[:n_record].astype(np.float64))
        reached = np.flatnonzero(magnitude >= magnitude.max() / 2) if magnitude.max() else []
        if not len(reached):
            pytest.fail(f'P1 n_record={n_record}: drive not finished')
        n_half = int(reached[0])
        groups.setdefault((drive.component, drive.k, n_half), []).append(drive)
    owner, = (o for o in call.product._prepared_solve.measurement.owners if o.kind == 'coax')
    arrivals = []
    for channel in owner.channels:
        records = _centres(grid, channel.nodes)
        candidates = []
        for (component, k, n_half), entries in groups.items():
            centres = _centres(grid, entries)
            distance = float(np.linalg.norm(centres[:, None, :] - records[None, :, :], axis=-1).min())
            arrival = n_half + math.ceil(distance / (C0 * float(grid.dt)))
            candidates.append(arrival)
            print(f'P1 n_record={n_record} record={channel.name} drive={component}@{k} '
                  f'n_half={n_half} d={distance:.17g} dt={float(grid.dt):.17g} arrival={arrival}', file=sys.stderr)
        arrivals.append(min(candidates))
    print(f'P1 n_record={n_record} arrivals={arrivals}', file=sys.stderr)
    assert arrivals and all(60 < arrival <= 300 for arrival in arrivals), arrivals


def _t_scene():
    """A3.1 closed TF/SF box, enclosing NTFF box and minus-x E-layer probe."""
    sim = Simulation(freq_max=10e9, domain=(.06, .06, .06), dx=.0015,
                     boundary='cpml', cpml_layers=8)
    sim.add_tfsf_source(closed_box=True)
    sim.add(Box((.0255, .0255, .0255), (.0345, .0345, .0345)), material='pec')
    grid = sim._build_grid()
    bounds = sim.tfsf_box_indices()
    low = tuple(float(grid.node_of(a, bounds[a][0] - 2)) for a in 'xyz')
    high = tuple(float(grid.node_of(a, bounds[a][1] + 2)) for a in 'xyz')
    sim.add_ntff_box(low, high)
    probe = (bounds['x'][0], (bounds['y'][0] + bounds['y'][1]) // 2,
             (bounds['z'][0] + bounds['z'][1]) // 2)
    sim.add_probe(tuple(float(grid.node_of(a, i)) for a, i in zip('xyz', probe)), 'ez')
    return sim


@pytest.mark.slow
def test_p2_tfsf_cap(monkeypatch):
    """Main's stop diagnostic must say cap at four times its own drive end."""
    import rfx.measurement.record_end as record_end

    ends = []
    original = record_end.drive_end

    def read_end(*args, **kwargs):
        end = original(*args, **kwargs)
        ends.append(end)
        return end

    with monkeypatch.context() as patch:
        patch.setattr(record_end, 'drive_end', read_end)
        _capture(patch, _t_scene(), until_decay=DECAY_THRESHOLD, decay_max_steps=10000)
    drive_end, = ends
    assert drive_end is not None, ends
    observations = []
    for factor in (4, 1.5):
        cap = int(factor * drive_end)
        with monkeypatch.context() as patch:
            patch.setattr(record_end, 'drive_end', read_end)
            result = _t_scene().run(until_decay=DECAY_THRESHOLD, decay_max_steps=cap,
                                    skip_preflight=True)
        diagnostic, = (d for d in result.diagnostics if d.code == 'until_decay.stop')
        criterion = diagnostic.values['criterion']
        observations.append((factor, cap, ends[-1], criterion, diagnostic.values['stop_step']))
        print(f'P2 drive_end={drive_end} factor,cap,run_drive_end,criterion,stop_step={observations[-1]} '
              f'field=Result.diagnostics[code=until_decay.stop].values[criterion]', file=sys.stderr)
        if criterion == 'cap':
            break
    assert observations[0][3] == 'cap', observations
