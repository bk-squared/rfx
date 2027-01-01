"""Vector padding (internal switch) leaves every reported number unchanged.

The uniform single-device step may allocate its arrays with padded extents
(``aligned``: z to a multiple of 4; ``odd``: one cell on each even axis). The
physical cells, probes, ports, planes and snapshots must not see the pad: on
the CPU each padded run returns the unpadded run's bytes, or, for the cases
listed in ``NOT_BITWISE``, stays within the bars below. For every scene and
both targets, one padded step from an unpadded state stays within nine last
bits of the field, and every operand the padded step reads equals the unpadded
operand on the physical cells. Paths this stage does not pad refuse a forced
pad. ``"auto"`` applies the gate table's one measured row, ``"aligned_slow"``
on compute capability 8.6 with jax 0.10.2, and pads nothing on every other
device kind.
"""

import dataclasses
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, GaussianPulse, Simulation, SnapshotSpec, lorentz_pole
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.stepping import vector_pad

FIELDS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')
TARGETS = ('aligned', 'odd')
N_STEPS = 60
FREQS = jnp.array([4e9, 6e9, 8e9])
PULSE = GaussianPulse(f0=6e9, bandwidth=.8)
OBSERVED = ('time_series', 's_params', 'snapshots', 'dft_planes', 'flux_monitors',
            'lumped_port_sparams', 'wire_port_sparams')


def _walls(**faces):
    return BoundarySpec(**{a: faces.get(a, 'pec') for a in 'xyz'})


def scene(name):
    """A small closed or open box; lengths give axes that are not multiples of 4."""
    if name == 'vacuum':
        sim = Simulation(freq_max=10e9, domain=(.0113, .0071, .0052), dx=.001,
                         boundary=_walls(), cpml_layers=0, snap='declared')
    elif name == 'cpml_port':
        sim = Simulation(freq_max=10e9, domain=(.0103, .0071, .0052), dx=.001,
                         boundary=BoundarySpec(**dict.fromkeys('xyz', 'cpml')), cpml_layers=4,
                         snap='declared')
        sim.add_material('brick', eps_r=2.2)
        sim.add(Box((.004, .002, .001), (.008, .005, .004)), material='brick')
        sim.add_port((.003, .003, .002), 'ez', impedance=50.)
        sim.add_dft_plane_probe(axis='z', coordinate=.003, component='ez', freqs=FREQS, name='plane')
        sim.add_flux_monitor(axis='x', coordinate=.009, freqs=FREQS, name='flux')
    elif name == 'pec_pmc_slab':
        sim = Simulation(freq_max=10e9, domain=(.0113, .0071, .0052), dx=.001,
                         boundary=_walls(x=Boundary('pec', 'pmc')), cpml_layers=0, snap='declared')
        sim.add_material('slab', eps_r=4., sigma=.01, mu_r=1.5,
                         debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)])
        sim.add(Box((.007, .001, .001), (.0113, .006, .004)), material='slab')
    elif name == 'lorentz':
        sim = Simulation(freq_max=10e9, domain=(.0113, .0071, .0052), dx=.001,
                         boundary=_walls(), cpml_layers=0, snap='declared')
        sim.add_material('disp', eps_r=2., lorentz_poles=[lorentz_pole(2.0, 2 * np.pi * 6e9, 1e9)])
        sim.add(Box((.006, .002, .001), (.010, .006, .004)), material='disp')
    elif name == 'periodic_x':
        sim = Simulation(freq_max=10e9, domain=(.010, .0071, .0052), dx=.001,
                         boundary=_walls(x='periodic'), cpml_layers=0, snap='declared')
        sim.add_material('slab', eps_r=3.)
        sim.add(Box((0., .001, .001), (.010, .003, .004)), material='slab')
    elif name == 'kerr':
        sim = Simulation(freq_max=10e9, domain=(.0113, .0071, .0052), dx=.001,
                         boundary=_walls(), cpml_layers=0, snap='declared')
        sim.add_material('kerr', eps_r=2., chi3=1e-18)
        sim.add(Box((.006, .002, .001), (.008, .004, .003)), material='kerr')
    elif name == 'mixed':
        sim = Simulation(freq_max=10e9, domain=(.0113, .0071, .0052), dx=.001,
                         boundary=_walls(), cpml_layers=0, snap='declared')
        sim.add_material('mixed', eps_r=2., debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)],
                         lorentz_poles=[lorentz_pole(2.0, 2 * np.pi * 6e9, 1e9)])
        sim.add(Box((.006, .002, .001), (.010, .006, .004)), material='mixed')
    else:
        raise ValueError(name)
    if name != 'cpml_port':
        sim.add_source((.003, .004, .003), 'ez', amplitude_kind='current', waveform=PULSE)
    sim.add_probe((.009, .005, .002), 'ez')
    sim.add_probe((.002, .002, .004), 'hy')
    return sim


SCENES = ('vacuum', 'cpml_port', 'pec_pmc_slab', 'lorentz', 'periodic_x', 'kerr', 'mixed')


def observed(result):
    """Every array a user receives from ``result``, by name."""
    out = {}
    for name in OBSERVED:
        leaves = jax.tree_util.tree_leaves_with_path(getattr(result, name, None))
        for path, leaf in leaves:
            if isinstance(leaf, (np.ndarray, jax.Array)) and np.issubdtype(np.asarray(leaf).dtype, np.number):
                out[name + jax.tree_util.keystr(path)] = np.asarray(leaf)
    state = getattr(result, 'state', None)
    if state is not None:
        for c in FIELDS:
            out['state.' + c] = np.asarray(getattr(state, c))
    return out


def assert_bitwise(ref, got, label):
    assert ref.keys() == got.keys(), f'{label}: outputs {sorted(ref)} vs {sorted(got)}'
    failures = []
    for key in ref:
        a, b = ref[key], got[key]
        assert a.shape == b.shape, f'{label} {key}: shape {a.shape} vs {b.shape}'
        if a.tobytes() == b.tobytes():
            continue
        diff = np.abs(b.astype(np.complex128) - a.astype(np.complex128))
        peak = float(np.max(np.abs(a))) if a.size else 0.
        where = np.unravel_index(int(np.argmax(diff != 0)), a.shape) if a.ndim else ()
        failures.append(
            f'{key}: max|diff|={np.nanmax(diff):.3e}, peak={peak:.3e}, '
            f'ratio={np.nanmax(diff) / max(peak, 1e-300):.3e}; first at {tuple(map(int, where))}: '
            f'{a[where]!r} vs {b[where]!r}')
    if failures:
        pytest.fail(f'{label}: not bitwise\n  ' + '\n  '.join(failures))


def lumped(sim):
    return any(p.impedance for p in sim._ports)


def run_record(sim, target, **extra):
    """run() with a snapshot of every field each 5 steps; returns (outputs, plans)."""
    kwargs = dict(n_steps=N_STEPS, skip_preflight=True,
                  snapshot=SnapshotSpec(interval=5, components=FIELDS))
    kwargs.update(compute_s_params=True, s_param_freqs=FREQS) if lumped(sim) else kwargs.update(
        compute_s_params=False)
    kwargs.update(extra)
    with vector_pad.force_pad(target), vector_pad.record_plans() as plans:
        out = observed(sim.run(**kwargs))
    return out, plans


NOT_BITWISE = {
    ('run', 'vacuum', 'odd'), ('run', 'pec_pmc_slab', 'odd'), ('run', 'lorentz', 'odd'),
    ('forward', 'cpml_port', 'aligned'), ('forward', 'cpml_port', 'odd'),
    ('forward', 'lorentz', 'aligned'), ('forward', 'lorentz', 'odd'),
    ('vmap', 'vacuum', 'odd'), ('one_axis', 'vacuum', (0, 1, 0)),
    ('run', 'kerr', 'aligned'), ('run', 'kerr', 'odd'),
    ('run', 'mixed', 'aligned'), ('run', 'mixed', 'odd'),
}


ONE_STEP_BAR = 9 * 2.0 ** -23
RECORD_BAR = 1e-4
LENGTHS = (N_STEPS, 2 * N_STEPS, 4 * N_STEPS)
STEP_BAR = 1.2e-7


def _ratio(diff, bar):
    """max of difference / bar (0 where the difference is 0; inf where only the bar is)."""
    diff, bar = np.broadcast_arrays(np.asarray(diff, np.float64), np.asarray(bar, np.float64))
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(diff == 0, 0., diff / bar)
    return float(np.max(ratio)) if ratio.size else 0.


def family_sums(snapshots):
    """S(n) per family from per-step snapshots of all six components of the unpadded run."""
    def peak(c):
        record = np.asarray(snapshots[c])
        return np.abs(record).reshape(len(record), -1).max(axis=1).astype(np.float64)
    return {f: np.cumsum(np.max([peak(f + a) for a in 'xyz'], axis=0)) for f in 'eh'}


def family_peaks(snapshots, driven):
    """Per family, the largest |field| over a per-step record, driven cells left out."""
    def peak(c):
        return float(np.max(np.where(driven[c], 0., np.abs(np.asarray(snapshots[c], np.float64)))))
    return {f: max(peak(f + a) for a in 'xyz') for f in 'eh'}


def probe_families(name):
    """The family of each probe column, in the order the scene adds its probes."""
    return tuple(p.component[0] for p in scene(name)._probes)


def bar_ratios(ref, got, *, peaks=None, probes=()):
    """difference / bar (ii) for every output (> 1 fails)."""
    assert ref.keys() == got.keys(), f'outputs {sorted(ref)} vs {sorted(got)}'
    ratios = {}
    for key, a in ref.items():
        b = got[key]
        assert a.shape == b.shape, f'{key}: shape {a.shape} vs {b.shape}'
        if not a.size:
            continue
        diff = np.abs(b.astype(np.complex128) - a.astype(np.complex128))
        if key.startswith('snapshots'):
            ratios[key] = _ratio(diff.max(), RECORD_BAR * peaks[key[len("snapshots['")]])
        elif key.startswith('state.'):
            ratios[key] = _ratio(diff.max(), RECORD_BAR * peaks[key[len('state.')]])
        elif key == 'time_series':
            assert a.shape[1] == len(probes), f'time_series columns {a.shape[1]}, probes {probes}'
            for column, f in enumerate(probes):
                ratios[f'time_series[{column}] ({f})'] = _ratio(diff[:, column].max(), RECORD_BAR * peaks[f])
        else:
            ratios[key] = _ratio(diff.max(), RECORD_BAR * np.abs(a).max())
    return ratios


def accumulated_law(ref, got):
    """Evidence only: max over steps of the family difference / (STEP_BAR x S(n))."""
    ref = {c: np.asarray(ref[f"snapshots['{c}']"], np.float64) for c in FIELDS}
    got = {c: np.asarray(got[f"snapshots['{c}']"], np.float64) for c in FIELDS}
    sums = family_sums(ref)
    out = {}
    for f in 'eh':
        worst = np.max([np.abs(got[f + a] - ref[f + a]).reshape(len(sums[f]), -1).max(axis=1)
                        for a in 'xyz'], axis=0)
        out['r_' + f.upper()] = _ratio(worst, STEP_BAR * sums[f])
    return out


def assert_bars(label, by_length):
    """Every ratio at every record length at most 1; per output, the ratios at N, 2N, 4N."""
    lengths = list(by_length)
    keys = sorted(set().union(*by_length.values()))
    rows = [f'{k}: ' + ', '.join(f'{by_length[n].get(k, float("nan")):.3e}' for n in lengths)
            for k in keys]
    worst = max((max(r.values()) for r in by_length.values() if r), default=0.)
    text = f'{label}: difference / bar at N = {lengths}\n  ' + '\n  '.join(rows)
    sys.stderr.write('BAR ' + text.replace('\n', '\nBAR ') + '\n')
    assert worst <= 1., text


def run_lengths(name, target, label):
    """Bars (ii) at N, 2N, 4N for run() on ``name``, with every field snapshotted each step."""
    driven = driven_cells(name)
    by_length, evidence = {}, {}
    for n in LENGTHS:
        snap = SnapshotSpec(interval=1, components=FIELDS)
        ref, _ = run_record(scene(name), 'off', n_steps=n, snapshot=snap)
        got, plans = run_record(scene(name), target, n_steps=n, snapshot=snap)
        assert_padded(plans, f'{label} N={n}')
        peaks = family_peaks({c: ref[f"snapshots['{c}']"] for c in FIELDS}, driven)
        by_length[n] = bar_ratios(ref, got, peaks=peaks, probes=probe_families(name))
        evidence[n] = accumulated_law(ref, got)
    sys.stderr.write(f'EVIDENCE {label}: accumulated law at N = {list(evidence)}: ' + '; '.join(
        f'{k} ' + ', '.join(f'{evidence[n][k]:.3e}' for n in evidence) for k in ('r_E', 'r_H')) + '\n')
    assert_bars(label, by_length)



def assert_padded(plans, label):
    assert plans, f'{label}: no uniform run recorded a plan'
    for plan in plans:
        assert plan.active and plan.padded != plan.shape, f'{label}: plan {plan} pads nothing'


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('name', SCENES)
def test_run_padded_is_bitwise_or_within_bars(name, target):
    if ('run', name, target) in NOT_BITWISE:
        run_lengths(name, target, f'run {name}/{target}')
        jax.clear_caches()
        return
    ref, ref_plans = run_record(scene(name), 'off')
    assert ref_plans and not any(p.active for p in ref_plans)
    got, plans = run_record(scene(name), target)
    assert_padded(plans, f'{name}/{target}')
    assert_bitwise(ref, got, f'run {name}/{target}')
    jax.clear_caches()


@pytest.mark.parametrize('target', TARGETS)
def test_run_until_decay_padded_is_bitwise(target):
    kwargs = dict(until_decay=1e-3, decay_check_interval=20, decay_min_steps=40, decay_max_steps=200)
    ref, _ = run_record(scene('vacuum'), 'off', **kwargs)
    got, plans = run_record(scene('vacuum'), target, **kwargs)
    assert_padded(plans, f'until_decay/{target}')
    assert_bitwise(ref, got, f'run until_decay/{target}')
    jax.clear_caches()


def _forward_objective(name, n_steps=N_STEPS, **kw):
    sim = scene(name)
    shape = sim._build_realized_grid().shape

    def objective(eps):
        result = sim.forward(n_steps=n_steps, eps_override=eps, skip_preflight=True,
                             port_s11_freqs=FREQS if lumped(sim) else None, **kw)
        value = jnp.sum(result.time_series ** 2)
        if result.s_params is not None:
            value = value + jnp.sum(jnp.abs(result.s_params) ** 2)
        return value, result

    eps = jnp.ones(shape, jnp.float32).at[4:7, 2:5, 1:4].set(2.5)
    return objective, eps


def _forward_outputs(result):
    out = {'time_series': np.asarray(result.time_series)}
    if result.s_params is not None:
        out['s_params'] = np.asarray(result.s_params)
    return out


def _forward_records(name, mode, n_steps):
    objective, eps = _forward_objective(name, n_steps)
    tangent = jnp.zeros_like(eps).at[5, 3, 2].set(1.)
    with vector_pad.force_pad(mode), vector_pad.record_plans() as plans:
        (value, result) = objective(eps)
        _, dvalue = jax.jvp(lambda e: objective(e)[0], (eps,), (tangent,))
        grad = jax.grad(lambda e: objective(e)[0])(eps)
    return dict(_forward_outputs(result), value=np.asarray(value),
                jvp=np.asarray(dvalue), grad=np.asarray(grad)), plans


def _forward_family_peaks(name, n_steps):
    """Family peaks of an unpadded forward() of the same model, from per-step snapshots.

    forward() returns no fields, so a separate unpadded forward() value call is
    run with every field snapshotted each step (the time step reads
    ``rfx.simulation.run`` at call time). Only the scale is taken from it.
    """
    import rfx.simulation as simulation
    objective, eps = _forward_objective(name, n_steps)
    real, captured = simulation.run, []

    def run(*args, **kwargs):
        kwargs['snapshot'] = SnapshotSpec(interval=1, components=FIELDS)
        result = real(*args, **kwargs)
        captured.append(result.snapshots)
        return result

    simulation.run = run
    try:
        with vector_pad.force_pad('off'):
            objective(eps)
    finally:
        simulation.run = real
    assert len(captured) == 1, f'{name}: {len(captured)} uniform runs in one forward()'
    return family_peaks(captured[0], driven_cells(name))


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('name', ('cpml_port', 'lorentz'))
def test_forward_value_jvp_grad_padded_bitwise_or_within_bars(name, target):
    label = f'forward {name}/{target}'
    lengths = LENGTHS if ('forward', name, target) in NOT_BITWISE else (N_STEPS,)
    by_length = {}
    for n in lengths:
        ref, ref_plans = _forward_records(name, 'off', n)
        got, plans = _forward_records(name, target, n)
        assert not any(p.active for p in ref_plans)
        assert_padded(plans, f'{label} N={n}')
        if lengths == (N_STEPS,):
            assert_bitwise(ref, got, label)
        else:
            by_length[n] = bar_ratios(ref, got, peaks=_forward_family_peaks(name, n),
                                      probes=probe_families(name))
    if by_length:
        assert_bars(label, by_length)
    jax.clear_caches()


@pytest.mark.parametrize('target', TARGETS)
def test_vmap_over_forward_padded_bitwise_or_within_bars(target):
    label = f'vmap forward vacuum/{target}'
    lengths = LENGTHS if ('vmap', 'vacuum', target) in NOT_BITWISE else (N_STEPS,)
    by_length = {}
    for n in lengths:
        objective, eps = _forward_objective('vacuum', n)
        batch = jnp.stack([eps, eps * 1.5])
        outs = {}
        for mode in ('off', target):
            with vector_pad.force_pad(mode), vector_pad.record_plans() as plans:
                outs[mode] = ({'value': np.asarray(jax.vmap(lambda e: objective(e)[0])(batch))}, plans)
        assert_padded(outs[target][1], f'{label} N={n}')
        if lengths == (N_STEPS,):
            assert_bitwise(outs['off'][0], outs[target][0], label)
        else:
            by_length[n] = bar_ratios(outs['off'][0], outs[target][0])
    if by_length:
        assert_bars(label, by_length)
    jax.clear_caches()


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('name', ('vacuum', 'cpml_port', 'kerr'))
def test_pad_contents_do_not_reach_physical_cells(name, target):
    """Fill every pad cell of the fields and psi with large random values.

    The Kerr seed is 1e10, because Kerr squares the field in every cell and a 1e30 seed would overflow float32.
    """
    ref, _ = run_record(scene(name), target)
    with vector_pad.seed_pad(12345, magnitude=1e10 if name == 'kerr' else 1e30):
        got, plans = run_record(scene(name), target)
    assert_padded(plans, f'seeded {name}/{target}')
    assert_bitwise(ref, got, f'seeded {name}/{target}')
    jax.clear_caches()


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('name', ('kerr', 'mixed'))
def test_pad_cells_hold_exact_zero_after_the_run(name, target, monkeypatch):
    """Every pad cell of the fields and pole states is exactly 0 at the end; every value is finite.

    The pad's coefficients (Kerr chi3, the mixed poles' vacuum values) are then
    never multiplied into a physical cell.
    """
    real, seen = vector_pad.unpad_carry, []

    def unpad(carry, plan):
        seen.append((jax.tree_util.tree_map(np.asarray, {k: carry[k] for k in ('fdtd', 'debye', 'lorentz')
                                                         if k in carry}), plan))
        return real(carry, plan)

    monkeypatch.setattr(vector_pad, 'unpad_carry', unpad)
    label = f'pad cells {name}/{target}'
    _, plans = run_record(scene(name), target)
    assert_padded(plans, label)
    assert seen, f'{label}: the padded run never unpadded its carry'
    for carry, plan in seen:
        pad = np.ones(plan.padded, dtype=bool)
        pad[plan.physical] = False
        assert pad.any(), plan
        checked = 0
        for path, leaf in jax.tree_util.tree_leaves_with_path(carry):
            if leaf.ndim < 3 or leaf.shape[-3:] != plan.padded:
                continue
            key = jax.tree_util.keystr(path)
            assert np.isfinite(leaf).all(), f'{label} {key}: {np.count_nonzero(~np.isfinite(leaf))} values not finite'
            values = leaf[..., pad]
            assert not values.any(), (f'{label} {key}: {np.count_nonzero(values)} pad cells not 0, '
                                      f'max |value| {np.abs(values).max():.3e}')
            checked += 1
        assert checked >= 6, f'{label}: {checked} per-cell arrays checked'
    jax.clear_caches()


def test_plan_targets():
    plan = vector_pad.plan_pad((20, 17, 15), target='aligned', periodic_axes=(False,) * 3)
    assert plan.padded == (20, 17, 16)
    plan = vector_pad.plan_pad((32, 32, 113), target='aligned', periodic_axes=(False,) * 3)
    assert plan.padded == (32, 32, 116)
    plan = vector_pad.plan_pad((20, 17, 14), target='odd', periodic_axes=(False,) * 3)
    assert plan.padded == (21, 17, 15)
    plan = vector_pad.plan_pad((10, 8, 6), target='odd', periodic_axes='x')
    assert plan.padded == (10, 9, 7)
    plan = vector_pad.plan_pad((10, 8, 1), target='aligned', periodic_axes='', two_d=True)
    assert not plan.active


def test_plan_aligned_slow():
    none = (False, False, False)
    plan = vector_pad.plan_pad((364, 365, 113), target='aligned_slow', periodic_axes=none)
    assert plan.pad == (0, 0, 3)
    assert plan.padded == (364, 365, 116)
    for shape in ((365, 365, 113), (366, 365, 113), (364, 365, 112)):
        plan = vector_pad.plan_pad(shape, target='aligned_slow', periodic_axes=none)
        assert plan.pad == (0, 0, 0), shape
        assert plan.padded == shape
    plan = vector_pad.plan_pad((364, 365, 29), target='aligned_slow', periodic_axes=none)
    assert plan.pad == (0, 0, 3)
    plan = vector_pad.plan_pad((364, 365, 113), target='aligned_slow', periodic_axes=(False, False, True))
    assert plan.pad == (0, 0, 0)
    plan = vector_pad.plan_pad((364, 365, 113), target='aligned_slow', periodic_axes=none, two_d=True)
    assert plan.pad == (0, 0, 0)


def test_auto_pads_nothing_until_measured(monkeypatch):
    """Off the gate table's one row (here the CPU), ``"auto"`` pads nothing."""
    assert vector_pad._MEASURED_GAIN == {('8.6', '0.10.2'): 'aligned_slow'}
    assert vector_pad.requested_target() == 'auto'
    monkeypatch.setattr(vector_pad, '_device_kind', lambda: ('cpu', '0.10.2'))
    with vector_pad.record_plans() as plans:
        scene('vacuum').run(n_steps=4, skip_preflight=True, compute_s_params=False)
    assert plans and all(p.pad == (0, 0, 0) and p.target == 'off' for p in plans)


@pytest.mark.parametrize('kind, expected', [
    (('8.6', '0.10.2'), 'aligned_slow'),
    (('8.9', '0.10.2'), 'off'),
    (('cpu', '0.10.2'), 'off'),
    (('8.6', '0.11.1'), 'off'),
])
def test_resolve_target_follows_the_gate_table(kind, expected, monkeypatch):
    monkeypatch.setattr(vector_pad, '_device_kind', lambda: kind)
    assert vector_pad.resolve_target() == expected
    with vector_pad.force_pad('odd'):
        assert vector_pad.resolve_target() == 'odd'


def _slow_class_scene():
    """A PEC box of (12, 11, 9) cells: the cell count is a multiple of 4 and nz is not."""
    sim = Simulation(freq_max=16e9, domain=(22e-3, 20e-3, 16e-3), dx=2e-3, boundary=_walls(),
                     cpml_layers=0)
    sim.add_source((4e-3, 10e-3, 8e-3), 'ez', amplitude_kind='current', waveform=PULSE)
    sim.add_probe((18e-3, 12e-3, 6e-3), 'ez')
    return sim


def test_forced_aligned_slow_pads_a_slow_class_grid():
    sim = _slow_class_scene()
    assert tuple(sim._build_grid().shape) == (12, 11, 9)
    with vector_pad.force_pad('aligned_slow'), vector_pad.record_plans() as plans:
        sim.run(n_steps=4, skip_preflight=True, compute_s_params=False)
    assert len(plans) == 1, plans
    assert plans[0].pad == (0, 0, 3)
    assert plans[0].padded == (12, 11, 12)
    assert plans[0].target == 'aligned_slow'
    jax.clear_caches()


def _subgridded():
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .012), dx=.001, boundary=_walls(),
                     cpml_layers=0, snap='declared')
    sim.add_refinement(z_range=(.004, .008), ratio=2, validation='research')
    sim.add_source((.006, .006, .006), 'ez', amplitude_kind='current', waveform=PULSE)
    sim.add_probe((.005, .006, .006), 'ez')
    return sim


def _fourth_order():
    sim = Simulation(freq_max=10e9, domain=(.0113, .0071, .0052), dx=.001, boundary=_walls(),
                     cpml_layers=0, stencil_order=4, snap='declared')
    sim.add_source((.003, .004, .003), 'ez', amplitude_kind='current', waveform=PULSE)
    sim.add_probe((.005, .004, .003), 'ez')
    return sim


REFUSALS = {
    'subgridded': (lambda: _subgridded().run(n_steps=8, skip_preflight=True, compute_s_params=False),
                   'subgridded'),
    'distributed': (lambda: scene('vacuum').run(n_steps=8, skip_preflight=True, compute_s_params=False,
                                                devices=jax.devices('cpu')[:2]),
                    'distributed'),
    'stencil_order_4': (lambda: _fourth_order().run(n_steps=8, skip_preflight=True, compute_s_params=False),
                        'stencil_order=4'),
}


@pytest.mark.parametrize('path', sorted(REFUSALS))
def test_unpadded_paths_refuse_a_forced_pad(path):
    call, words = REFUSALS[path]
    with vector_pad.force_pad('aligned'), pytest.raises(NotImplementedError, match='vector padding') as info:
        call()
    assert words in str(info.value)
    jax.clear_caches()


@pytest.mark.parametrize('path', sorted(REFUSALS))
def test_unpadded_paths_refuse_a_forced_aligned_slow(path):
    call, words = REFUSALS[path]
    with vector_pad.force_pad('aligned_slow'), pytest.raises(NotImplementedError, match='vector padding') as info:
        call()
    assert words in str(info.value)
    jax.clear_caches()


def test_unknown_operands_have_no_pad_rule():
    plan = vector_pad.plan_pad((4, 4, 5), target='aligned', periodic_axes=(False,) * 3)
    with pytest.raises(ValueError, match='no pad rule'):
        vector_pad.pad_invariants({'something_new': jnp.zeros((4, 4, 5))}, plan)
    with pytest.raises(ValueError, match='no pad rule'):
        vector_pad.pad_carry({'fdtd_shadow': None}, plan)
    with pytest.raises(ValueError, match='not per-cell'):
        vector_pad.pad_cells(jnp.zeros((4, 4, 6)), plan, 0.)


ONE_AXIS_PADS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 0, 2))


def one_axis_plan(pad):
    """A ``plan_pad`` whose every forced plan pads exactly ``pad``."""
    real = vector_pad.plan_pad

    def plan(shape, *, target, periodic_axes, two_d=False):
        base = real(shape, target='off', periodic_axes=periodic_axes, two_d=two_d)
        if target == 'off':
            return base
        return vector_pad.PadPlan(base.shape, tuple(n + p for n, p in zip(base.shape, pad)), pad, target)

    return plan


@pytest.mark.parametrize('pad', ONE_AXIS_PADS)
def test_one_axis_pad_is_bitwise_or_within_bars(pad, monkeypatch):
    """Each axis's pad alone, by one and two cells (the targets combine these)."""
    monkeypatch.setattr(vector_pad, 'plan_pad', one_axis_plan(pad))
    if ('one_axis', 'vacuum', pad) in NOT_BITWISE:
        run_lengths('vacuum', 'aligned', f'run vacuum pad {pad}')
        jax.clear_caches()
        return
    ref, _ = run_record(scene('vacuum'), 'off')
    got, plans = run_record(scene('vacuum'), 'aligned')
    assert_padded(plans, f'pad {pad}')
    assert_bitwise(ref, got, f'run vacuum pad {pad}')
    jax.clear_caches()


class _Captured(BaseException):
    """Stops a run at its scan once the time step is captured.

    A BaseException, so no runner handler for ``Exception`` takes it.
    """


def captured_step(name, target, n_steps):
    """The time step one run() of ``name`` builds, captured before its scan runs.

    Returns ``({'invariants', 'body', 'init', 'xs'}, plans)``: what the step reads
    besides its carry (after padding, before the scan), the scan body, its initial
    carry and its inputs. The run stops at the scan.
    """
    from rfx.measurement.accumulators import stored
    from rfx.stepping import segments, uniform_setup
    real_invariants, real_scan = uniform_setup.core_step_invariants, segments.plane_scan
    got = {}

    def invariants(*args, **kwargs):
        got['invariants'] = real_invariants(*args, **kwargs)
        return got['invariants']

    def scan(body, init, xs, *_):
        got.update(body=body, init=stored(init), xs=xs)
        raise _Captured

    sim = scene(name)
    kwargs = (dict(compute_s_params=True, s_param_freqs=FREQS) if lumped(sim) else
              dict(compute_s_params=False))
    uniform_setup.core_step_invariants, segments.plane_scan = invariants, scan
    try:
        with vector_pad.force_pad(target), vector_pad.record_plans() as plans:
            sim.run(n_steps=n_steps, skip_preflight=True, **kwargs)
    except _Captured:
        pass
    finally:
        uniform_setup.core_step_invariants, segments.plane_scan = real_invariants, real_scan
    assert set(got) == {'invariants', 'body', 'init', 'xs'}, f'{name}/{target}: captured {sorted(got)}'
    return got, plans


def _driven(ctx):
    """{component: cells a source or port drive writes}, from the step's own drive tables."""
    driven = {c: np.zeros(ctx.grid.shape, bool) for c in FIELDS}
    for drives in ctx.drives or ():
        for c, nodes in drives.nodes.items():
            driven[c][tuple(np.asarray(i) for i in nodes)] = True
    assert any(m.any() for m in driven.values()), 'no driven cell'
    return driven


def driven_cells(name):
    step, _ = captured_step(name, 'off', 1)
    return _driven(step['invariants']['ctx'])


def _arrays(tree, prefix):
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {prefix + jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves
            if isinstance(leaf, (np.ndarray, jax.Array))}


def step_operands(invariants):
    """Every array the step reads besides its carry, by name (the context field by field), without the coefficients
    that an unpadded plain run forms once from them."""
    out = {}
    for key, value in invariants.items():
        if key == 'loop_coefficients':
            continue
        if key != 'ctx':
            out.update(_arrays(value, key))
            continue
        for field in dataclasses.fields(value):
            if field.name != 'pad_plan':
                out.update(_arrays(getattr(value, field.name), 'ctx.' + field.name))
    return out


def assert_operands_cropped_bitwise(ref_invariants, got_invariants, label):
    """(iii): each padded operand, cropped to the unpadded extent, has the unpadded bytes."""
    ref, got = step_operands(ref_invariants), step_operands(got_invariants)
    assert ref.keys() == got.keys(), f'{label}: operands {sorted(ref)} vs {sorted(got)}'
    failures, padded = [], 0
    for key, a in ref.items():
        b = got[key]
        if b.dtype != a.dtype or b.ndim != a.ndim or any(m < n for m, n in zip(b.shape, a.shape)):
            failures.append(f'{key}: {a.dtype}{a.shape} vs padded {b.dtype}{b.shape}')
            continue
        padded += b.shape != a.shape
        crop = np.ascontiguousarray(b[tuple(slice(0, n) for n in a.shape)])
        if crop.tobytes() != np.ascontiguousarray(a).tobytes():
            failures.append(f'{key}: {int(np.count_nonzero(crop != a))} of {a.size} values differ '
                            f'on the physical cells')
    assert not failures, f'{label}: realized operands not bitwise\n  ' + '\n  '.join(failures)
    assert padded, f'{label}: no operand was padded'
    return len(ref), padded


PAIRED = ([(name, target, None) for name in SCENES for target in TARGETS]
          + [('vacuum', 'aligned', pad) for pad in ONE_AXIS_PADS])


@pytest.mark.parametrize('name, target, pad', PAIRED)
def test_one_step_from_one_state_and_realized_operands(name, target, pad, monkeypatch):
    """(i) one padded step from an unpadded state; (iii) the operands it reads, cropped.

    The unpadded step advances the unpadded carry (fields, CPML psi, pole states,
    records) to n = N, 2N, 4N. That carry, padded with the run's own plan, and the
    carry itself each take one step with the same scan inputs of step n. The
    expected side is the unpadded step.
    """
    if pad is not None:
        monkeypatch.setattr(vector_pad, 'plan_pad', one_axis_plan(pad))
    label = f'{name}/{target}' + (f' pad {pad}' if pad else '')
    off, _ = captured_step(name, 'off', LENGTHS[-1] + 1)
    on, plans = captured_step(name, target, LENGTHS[-1] + 1)
    assert_padded(plans, label)
    plan = plans[-1]
    count, padded = assert_operands_cropped_bitwise(off['invariants'], on['invariants'], label)
    assert_bitwise(_arrays(off['xs'], 'xs'), _arrays(on['xs'], 'xs'), f'{label} scan inputs')

    driven = _driven(off['invariants']['ctx'])
    keep = {c: jnp.asarray(~driven[c]) for c in FIELDS}
    body = off['body']

    def tracked(carry, x):
        carry, out = body(carry, x)
        fields = carry['fdtd']
        peaks = jnp.stack([jnp.max(jnp.where(keep[c], jnp.abs(getattr(fields, c)), 0.))
                           for c in FIELDS])
        return carry, (out[0], peaks)

    advance = jax.jit(lambda carry, xs: jax.lax.scan(tracked, carry, xs))
    states, probes, peaks, start, carry = {}, [], [], 0, off['init']
    for n in LENGTHS:
        carry, (p, k) = advance(carry, jax.tree_util.tree_map(lambda a: a[start:n], off['xs']))
        states[n], start = carry, n
        probes.append(np.asarray(p))
        peaks.append(np.asarray(k))
    peaks = np.concatenate(peaks).max(axis=0)
    scale = {'e': float(peaks[:3].max()), 'h': float(peaks[3:].max()),
             'probes': float(np.abs(np.concatenate(probes)).max())}

    step_off, step_on = jax.jit(off['body']), jax.jit(on['body'])
    shapes = [np.shape(leaf) for leaf in jax.tree_util.tree_leaves(on['init'])]
    by_length = {}
    for n in LENGTHS:
        x = jax.tree_util.tree_map(lambda a: a[n], off['xs'])
        state = vector_pad.pad_carry(states[n], plan)
        assert jax.tree_util.tree_structure(state) == jax.tree_util.tree_structure(on['init'])
        assert [np.shape(leaf) for leaf in jax.tree_util.tree_leaves(state)] == shapes
        ref, ref_out = step_off(states[n], x)
        got, got_out = step_on(state, x)
        ratios = {}
        for f in 'eh':
            worst = max(float(np.max(np.abs(
                np.asarray(getattr(got['fdtd'], c))[plan.physical].astype(np.float64)
                - np.asarray(getattr(ref['fdtd'], c), np.float64)))) for c in (f + 'x', f + 'y', f + 'z'))
            ratios[f.upper()] = _ratio(worst, ONE_STEP_BAR * scale[f])
        probe_diff = np.max(np.abs(np.asarray(got_out[0], np.float64) - np.asarray(ref_out[0], np.float64)))
        ratios['probes'] = _ratio(probe_diff, ONE_STEP_BAR * scale['probes'])
        by_length[n] = ratios
    sys.stderr.write(
        f'OPERANDS {label}: {count} operand arrays, {padded} padded, all bitwise when cropped; '
        f'driven cells {sum(int(m.sum()) for m in driven.values())}; scale E {scale["e"]:.4e} '
        f'H {scale["h"]:.4e} probes {scale["probes"]:.4e}\n')
    assert_bars(f'one step {label}', by_length)
    jax.clear_caches()


@pytest.mark.parametrize("target", ["aligned", "aligned_slow"])
def test_padded_mixed_poles_with_spatial_damping_match_unpadded(target):
    from rfx import drude_pole_map

    def run(mode):
        sim = Simulation(freq_max=15e9, domain=(.011, .010, .008), dx=.001, boundary="pec", cpml_layers=0)
        pole = drude_pole_map(2 * np.pi * 4e9, lambda x, y, z: 1e9 * (1 + x))
        sim.add_material("block", eps_r=2., debye_poles=[DebyePole(1., 1e-11)], lorentz_poles=[pole])
        sim.add(Box((.002,) * 3, (.006,) * 3), material="block")
        sim.add_source((.003,) * 3, "ez", waveform=PULSE, amplitude_kind="field")
        sim.add_probe((.004,) * 3, "ez")
        with vector_pad.force_pad(mode), vector_pad.record_plans() as plans:
            result = sim.forward(n_steps=32, skip_preflight=True, checkpoint=False)
        if mode != "off":
            assert_padded(plans, mode)
        return np.asarray(result.time_series)

    reference = run("off")
    assert np.max(abs(reference)) > 0
    np.testing.assert_allclose(run(target), reference, rtol=0, atol=9 * np.spacing(np.max(abs(reference))))
