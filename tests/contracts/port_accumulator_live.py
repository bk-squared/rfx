"""Inject exact terms at live adapters and observe their private step carries."""
from dataclasses import fields, is_dataclass
from functools import wraps

import jax
import jax.numpy as jnp
import numpy as np

from rfx import GaussianPulse, Simulation
from rfx.core.dft_utils import port_dft_phase
from rfx.measurement import coax_port, port_sampler, subgrid_lumped_dft
from tests.contracts import port_accumulator_assertions as judge

BINS = np.asarray([1e9], np.float32)
COMPANIONS = {
    'wire_sparam_accs': '_wire_sparam_comp',
    'lumped_sparam_accs': '_lumped_sparam_comp',
    'wire_refplane_accs': '_wire_refplane_comp',
    'wire_sparams': '_graded_sparam_comp',
    'coax_sparam_accs': '_coax_sparam_comp',
    'lumped_sparam_v': '_lumped_sparam_v_comp',
    'lumped_sparam_i': '_lumped_sparam_i_comp',
}
CHANNELS = {'wire_sparam_accs': (0, 1, 3, 4), 'wire_sparams': (0, 1, 3, 4),
            'lumped_sparam_accs': (0, 1, 2), 'wire_refplane_accs': (0, 1, 2)}
PUBLISHED = {'wire_port_sparams': (0, 1, 3, 4),
             'lumped_port_sparams': (0, 1, 2), 'wire_refplane_sparams': (0, 1, 2),
             'wire_sparams_raw': (0, 1, 3, 4)}


def published_totals(result):
    """Extract public numerical payloads without tracing metadata through transforms."""
    read = result.get if isinstance(result, dict) else lambda key: getattr(result, key, None)
    totals = {}
    for field in PUBLISHED:
        records = read(field)
        if records is not None:
            totals[field] = (tuple(records) if field == 'wire_sparams_raw'
                             else tuple(accs for _, accs in records))
    coax = read('coax_sparam_accs')
    if coax is not None:
        totals['coax_sparam_accs'] = coax
    return totals


def judge_publication(totals, kind, *, expected=2+2j, batch_shape=()):
    """Require every participating published bin to retain its complex64 bytes and schema."""
    required = {'wire': 'wire_port_sparams', 'lumped': 'lumped_port_sparams',
                'refplane': 'wire_refplane_sparams', 'coax': 'coax_sparam_accs'}[kind]
    assert required in totals, (kind, totals.keys())
    if kind == 'refplane':
        assert 'wire_port_sparams' in totals
    spectrum = np.full((*batch_shape, len(BINS)), expected, np.complex64)
    for field, records in totals.items():
        if field == 'coax_sparam_accs':
            assert records.ndim == len(batch_shape) + 2
            assert records.shape[:len(batch_shape)] == batch_shape
            assert records.shape[-1] == len(BINS)
            assert records.shape[-2] >= 3
            judge.exact(records, np.full(records.shape, expected, np.complex64))
            continue
        assert len(records) == (4 if field == 'wire_refplane_sparams' else 2 if kind == 'refplane' else 1), (field, len(records))
        channels = PUBLISHED[field]
        for accs in records:
            assert len(accs) == (5 if field in ('wire_port_sparams', 'wire_sparams_raw') else 3)
            for channel in channels:
                judge.exact(accs[channel], spectrum)
            if field in ('wire_port_sparams', 'wire_sparams_raw'):
                judge.exact(accs[2], np.zeros(spectrum.shape, np.complex64))


def corrupt_records(records):
    """Change only published participating channels, preserving metadata and the scan carry."""
    return tuple((meta, tuple(jnp.zeros_like(a) if k == 0 else a
                             for k, a in enumerate(accs))) for meta, accs in records)


def corrupt_packing(patch, kind):
    """Falsify the public record packer while retaining live adapters and compensated_add."""
    from rfx.measurement import port_records
    from rfx.stepping import uniform_slab_ports
    original = port_records.pack_port_records
    def packed(*args, **kwargs):
        wire, lumped = original(*args, **kwargs)
        return (corrupt_records(wire), lumped) if kind == 'wire' else (wire, corrupt_records(lumped))
    patch.setattr(port_records, 'pack_port_records', packed)
    patch.setattr(uniform_slab_ports, 'pack_port_records', packed)


def no_companions(value, seen=None):
    """Reject companions in public dictionaries, tuples and result dataclasses."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, dict):
        assert not set(value).intersection(COMPANIONS.values()), set(value)
        children = value.values()
    elif isinstance(value, (tuple, list)):
        assert not set(getattr(value, '_fields', ())).intersection(COMPANIONS.values())
        children = value
    elif is_dataclass(value):
        names = [f.name for f in fields(value)]
        assert not set(names).intersection(COMPANIONS.values())
        children = [getattr(value, f) for f in names]
    else:
        return
    for child in children:
        no_companions(child, seen)


def scene(kind, graded=False, boundary='pec'):
    """A small existing public port declaration, with two ports for planes."""
    if kind == 'refplane':
        from tests.locks.test_refplane_port_waves import _build_thru
        return _build_thru(reference_plane_cells=1)
    options = {'dz_profile': np.full(8, .001)} if graded else {}
    sim = Simulation(freq_max=3e9, domain=(.012, .008, .008), dx=.001,
                     boundary=boundary, cpml_layers=2, **options)
    if kind != 'disabled':
        for x in ((.003, .008) if kind == 'refplane' else (.003,)):
            sim.add_port((x, .004, .002), 'ez', impedance=50.,
                         waveform=GaussianPulse(f0=1e9, bandwidth=.8),
                         **({'extent': .002} if kind in ('wire', 'refplane') else {}),
                         **({'reference_plane_cells': 1} if kind == 'refplane' else {}))
    return sim


def inject_terms(patch, dt, *, distributed=False, subgrid=False):
    """Replace the production term functions, retaining every live adapter call."""
    assert not jax.config.x64_enabled, 'live binary32 controls require JAX_ENABLE_X64=0'
    expected = jnp.stack([port_dft_phase(jnp.int32(k), BINS, dt, dtype=jnp.complex64)[0]
                          for k in range(4)])
    if subgrid:
        expected = jnp.exp(-1j*2*jnp.pi*jnp.asarray(BINS)[0]*jnp.arange(4, dtype=jnp.float32)*dt)
    values = jnp.asarray([2**24*(1+1j), 1+1j, 1+1j, -2**24*(1+1j)], jnp.complex64)
    def term(phase):
        index = jnp.argmin(jnp.abs(phase[0]-expected))
        value = values[index]
        if distributed:
            value = jnp.where(jax.lax.axis_index('x') == 0, value, jnp.zeros_like(value))
        return jnp.broadcast_to(value, phase.shape).astype(phase.dtype)
    patch.setattr(port_sampler, '_ref_dft_term', lambda sample, phase: term(phase))
    patch.setattr(port_sampler, '_wire_dft_terms', lambda v, p, h: (term(p),)*3)
    patch.setattr(port_sampler, '_lumped_dft_terms', lambda v, p, h: (term(p),)*2)
    patch.setattr(port_sampler, '_refplane_dft_terms', lambda v, p, h: (term(p),)*3)
    patch.setattr(coax_port, '_coax_dft_term', lambda volts, p: jnp.broadcast_to(term(p), (len(volts), len(p))))
    patch.setattr(subgrid_lumped_dft, '_subgrid_lumped_terms', lambda v, i, p, dt: (term(p),)*2)


def observe_steps(patch, *, graded=False, distributed=False, mutation=None, target=None, channel=None, require_pad=False):
    """Observe actual canonical steps, optionally losing C once after term two."""
    from rfx.stepping import graded as nu, slab_wrap, slab_wrap_uniform, uniform
    module, name = (nu, 'make_graded_step') if graded else (uniform, 'make_uniform_step')
    original = getattr(module, name)
    events = []
    def record(rank, step, state):
        events.append((int(rank), int(step), jax.tree.map(np.asarray, state)))
    def factory(*args, **kwargs):
        if require_pad:
            plan = args[0].pad_plan
            assert plan is not None and any(plan.pad), 'UNAVAILABLE: padded canonical step not reached'
        advance = original(*args, **kwargs)
        @wraps(advance)
        def step(carry, *xs, **kw):
            index = xs[0][0] if graded else xs[0]
            carry = dict(carry)
            assert all(comp not in carry or total in carry for total, comp in COMPANIONS.items())
            for total, comp in COMPANIONS.items():
                if total not in carry or (target is not None and target != comp):
                    continue
                if mutation == 'delete':
                    del carry[comp]
                elif mutation == 'reset':
                    reset = lambda a: jnp.where(index == 2, jnp.zeros_like(a), a)
                    if channel is None:
                        carry[comp] = jax.tree.map(reset, carry[comp])
                    elif total in CHANNELS:
                        carry[comp] = tuple(tuple(reset(a) if k == channel else a
                            for k, a in enumerate(port)) for port in carry[comp])
                    else:
                        carry[comp] = carry[comp].at[channel].set(reset(carry[comp][channel]))
            output = advance(carry, *xs, **kw)
            assert all(comp not in output[0] or total in output[0] for total, comp in COMPANIONS.items())
            observed = {total: (output[0][total], output[0][comp])
                        for total, comp in COMPANIONS.items() if total in output[0]}
            rank = jax.lax.axis_index('x') if distributed else jnp.int32(0)
            jax.debug.callback(record, rank, index, observed)
            return output
        return step
    patch.setattr(module, name, factory)
    if distributed:
        patch.setattr(slab_wrap if graded else slab_wrap_uniform, name, factory)
    return events


def judge_events(events, *, distributed=False, expected_final=2+2j):
    """Check each participating channel and the untouched incident slot."""
    assert events, 'UNAVAILABLE: canonical adapter was not reached'
    ranks = (0, 1) if distributed else (0,)
    for rank in ranks:
        for step, value, correction in ((1, 2**24*(1+1j), -1-1j), (3, expected_final, 0j)):
            rows = [state for r, n, state in events if r == rank and n == step]
            assert rows, (rank, step, 'UNAVAILABLE: step carry not observed')
            for row in rows:
                assert row, 'UNAVAILABLE: enabled ports allocated no spectrum'
                for key, (totals, comps) in row.items():
                    selected = ((totals, comps),) if key not in CHANNELS else tuple(
                        (t[channel], c[channel]) for t, c in zip(totals, comps, strict=True)
                        for channel in CHANNELS[key])
                    for t, c in selected:
                        wanted_t = value if rank == 0 else 0j
                        wanted_c = correction if rank == 0 else 0j
                        judge.exact(t, np.full(np.shape(t), wanted_t, np.asarray(t).dtype))
                        judge.exact(c, np.full(np.shape(c), wanted_c, np.asarray(c).dtype))
                    if key in ('wire_sparams', 'wire_sparam_accs'):
                        for t, c in zip(totals, comps, strict=True):
                            judge.exact(t[2], np.zeros_like(t[2]))
                            judge.exact(c[2], np.zeros_like(c[2]))


def forced_pad_target(grid):
    """Choose a forced target that actually adds cells on this fixture."""
    from rfx.stepping.vector_pad import plan_pad
    for target in ('odd', 'aligned'):
        plan = plan_pad(grid.shape, target=target, periodic_axes=(False, False, False))
        if any(plan.pad):
            return target
    raise AssertionError('UNAVAILABLE: no padding on the fixture')


def call(sim, kind, entry, *, mode='fixed', devices=None, eps=None):
    """Use public run/forward options; no term hook enters a public signature."""
    options = dict(n_steps=4, skip_preflight=True)
    if devices is not None:
        options['devices'] = devices
    if mode == 'chunked':
        options['report_every'] = 2
    if mode == 'decay':
        options.pop('n_steps')
        options.update(until_decay=1e-30, decay_max_steps=4, decay_min_steps=4, decay_check_interval=2)
    if entry == 'run':
        return sim.run(**options, compute_s_params=kind != 'disabled', s_param_freqs=BINS if kind != 'disabled' else None)
    if devices is not None:
        options['distributed'] = True
    if eps is not None:
        options['eps_override'] = eps
    options['checkpoint'] = mode in ('remat', 'segments')
    if mode == 'segments':
        options['checkpoint_segments'] = 2
    if mode == 'graded_segments':
        options['checkpoint_every'] = 2
    if mode == 'warmup':
        options['n_warmup'] = 2
    return sim.forward(**options, port_s11_freqs=BINS if kind != 'disabled' else None)
