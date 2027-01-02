"""Path-independent plane sampling and streaming DFT accumulation.

On a CPU a plane without a time window, with at least ``BLOCK_MIN_BINS`` frequencies and ``BLOCK_MIN_SUMS``
sums (cells times frequencies), is carried as ``(paired, kept)``: ``kept`` holds its last ``BLOCK`` real samples,
and every ``BLOCK`` steps they are added to the sums as one matrix product. ``paired`` has two entries, for the
real and the imaginary part of the sums; each is a complex number made of the sum and its rounding compensation,
so an update that reads both needs no copy of them. The sums alone are short of the samples since the last full
block; ``plane_sums`` adds them.

Any other plane is carried as ``(sum, compensation)`` and updated at every step. The two are told apart by the
dtype of the second array, real or complex.

On a GPU the time loop adds the blocks itself (``rfx.stepping.plane_blocks``) where it is one compiled loop of a
known length from step 0. The step then only keeps the samples, and the first entry of its pair is empty.

The zeros that a plane starts from may be left unstored: ``unstored_zeros`` is a NumPy view of one number. The
loop makes them when it starts; ``stored`` does so for a loop that takes them as arrays.

In both forms a sum is off by rounding in proportion to the size of what was added, dt times the sum of
|sample|, not to its own size: at a frequency the source does not excite the terms cancel, and the sum keeps
fewer digits. The backward pass of a block keeps the step number alone, because the conditional is inside the
checkpoint; the other way round, the constant words of the phase would be stored at every step.
"""
import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._precision import HIGHEST
from rfx.backend import backend_class
from .dft import accumulate, compensated_add, phase as dft_phase
from .flux_weights import normal_h_neighbor
from .oblique import ObliquePhase
from .plan import field_channel


BLOCK = 16
BLOCK_MIN_BINS = 32
BLOCK_MIN_SUMS = 1024


def unstored_zeros(shape, dtype):
    return np.broadcast_to(np.zeros((), dtype), shape)


def is_unstored(a):
    return isinstance(a, np.ndarray) and a.size > 1 and not any(a.strides) and not a.flat[0]


def stored(carry):
    """The carry with the zeros that its planes start from as arrays."""
    if not carry.get("dft_planes"):
        return carry
    return {**carry, "dft_planes": jax.tree_util.tree_map(
        lambda a: jnp.zeros(a.shape, a.dtype) if is_unstored(a) else a, carry["dft_planes"])}


def large_enough(shape, window):
    return window == 'rect' and shape[0] >= BLOCK_MIN_BINS and np.prod(shape) >= BLOCK_MIN_SUMS


def kept_samples(total):
    return jnp.zeros((BLOCK, *total.shape[1:]), jnp.finfo(total.dtype).dtype)


def plane_carry(probes, *, real_samples=False):
    """Carried arrays of each plane; ``real_samples`` says that the path samples real fields."""
    def pair(p):
        unstored = is_unstored(p.accumulator) and (p.compensation is None or is_unstored(p.compensation))
        if unstored:
            compensation = p.accumulator
        else:
            compensation = jnp.zeros_like(p.accumulator) if p.compensation is None else p.compensation
        if real_samples and large_enough(p.accumulator.shape, p.window) and backend_class().name == "cpu":
            paired = (unstored_zeros((2, *p.accumulator.shape), p.accumulator.dtype) if unstored else
                      jnp.stack([jax.lax.complex(part(p.accumulator), part(compensation)) for part in (jnp.real, jnp.imag)]))
            return paired, kept_samples(p.accumulator)
        return p.accumulator, compensation
    return tuple(pair(p) for p in probes)


def _in_blocks(acc):
    return not jnp.issubdtype(acc[1].dtype, jnp.complexfloating)


def block_weight(meta, dt, first, dtype, count=BLOCK):
    """Weights of rows ``0 .. count - 1`` of the kept samples, row r being that of step ``first + r``; the others are zero."""
    channel, freqs = meta[0], meta[3]
    rows = jnp.arange(BLOCK)
    weight = jax.vmap(lambda n: dft_phase(n, freqs, dt, channel, dtype=dtype))(first + rows)
    weight = jnp.where((rows < count)[:, None], weight, 0)
    return jnp.concatenate((weight.real, weight.imag), axis=1)


def add_block(paired, samples, weight):
    term = jnp.matmul(weight.T, samples.reshape(BLOCK, -1), precision=HIGHEST).reshape(paired.shape)
    return jax.lax.complex(*compensated_add(paired.real, paired.imag, term))


def _add_kept(totals, kept, metadata, dt, first, count=BLOCK):
    return [add_block(paired, samples, block_weight(meta, dt, first, paired.dtype, count))
            for paired, samples, meta in zip(totals, kept, metadata)]


def plane_sums(accumulators, metadata, dt, step):
    """The sums of all planes after ``step`` steps, samples kept since the last full block included."""
    sums = [acc[0] for acc in accumulators]
    blocks = [i for i, acc in enumerate(accumulators) if _in_blocks(acc)]
    if blocks:
        count = jnp.asarray(step, jnp.int32) % BLOCK
        whole = _add_kept([sums[i] for i in blocks], [accumulators[i][1] for i in blocks],
                          [metadata[i] for i in blocks], dt, step - count, count)
        for i, paired in zip(blocks, whole):
            sums[i] = jax.lax.complex(*paired.real)
    return tuple(sums)


def plain_carry(accumulators, metadata, dt, step):
    """Every plane as ``(sum, compensation)`` after ``step`` steps, for a reader of the sums themselves."""
    return tuple((total, jnp.zeros_like(total)) if _in_blocks(acc) else acc
                 for total, acc in zip(plane_sums(accumulators, metadata, dt, step), accumulators))


def flux_carry(monitors):
    return tuple(
        tuple((a, jnp.zeros_like(a) if c is None else c)
              for a, c in zip(m[:4], (m.c_e1_dft, m.c_e2_dft, m.c_h1_dft, m.c_h2_dft)))
        for m in monitors)


def plane_result(probe, total):
    return probe._replace(accumulator=total, compensation=None)


def flux_result(monitor, totals):
    return monitor._replace(**dict(zip(('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft'), totals)),
                            c_e1_dft=None, c_e2_dft=None, c_h1_dft=None, c_h2_dft=None)


def plane_sample(state, component, axis, index, region=None):
    field = getattr(state, component)
    axes = [a for a in range(3) if a != axis]
    lo1, hi1, lo2, hi2 = region or (0, field.shape[axes[0]], 0, field.shape[axes[1]])
    slices = [slice(None)] * 3
    slices[axis] = index
    slices[axes[0]], slices[axes[1]] = slice(lo1, hi1), slice(lo2, hi2)
    if hi1 > field.shape[axes[0]] or hi2 > field.shape[axes[1]]:
        import jax.numpy as jnp
        value = jnp.take(field, index, axis=axis)
        value = jnp.take(value, jnp.arange(lo1, hi1) % field.shape[axes[0]], axis=0)
        return jnp.take(value, jnp.arange(lo2, hi2) % field.shape[axes[1]], axis=1)
    return field[tuple(slices)]


def _with_phase(meta, phase):
    return meta if phase is None else (*meta, phase)


def _split_phase(meta):
    return (meta[:-1], meta[-1]) if isinstance(meta[-1], ObliquePhase) else (meta, None)


def planes(state, accumulators, metadata, dt, step):
    updated, samples = [], []
    for acc, meta in zip(accumulators, metadata):
        (channel, axis, index, freqs, region, *window), phase = _split_phase(meta)
        length, name, alpha = window or (1, 'rect', .5)
        sample = plane_sample(state, channel.name, axis, index, region)
        if phase is not None:
            sample = phase.physical_plane(sample, axis, index, region)
        samples.append(sample)
        updated.append((acc[0], acc[1].at[step % BLOCK].set(sample.astype(acc[1].dtype))) if _in_blocks(acc)
                       else accumulate(acc, sample, step, freqs, dt, channel, total_steps=length, window=name, alpha=alpha))
    blocks = [i for i, acc in enumerate(accumulators) if _in_blocks(acc) and acc[0].size]
    if blocks:
        def add(totals, kept, step):
            return jax.lax.cond(
                step % BLOCK == BLOCK - 1,
                lambda totals, kept: _add_kept(totals, kept, [metadata[i] for i in blocks], dt, step - BLOCK + 1),
                lambda totals, kept: totals, totals, kept)
        totals = jax.checkpoint(add)([updated[i][0] for i in blocks], [updated[i][1] for i in blocks], step)
        for i, total in zip(blocks, totals):
            updated[i] = total, updated[i][1]
    return updated, samples


def flux_samples(state, axis, index, components, regions, normal_h_zero=False,
                 normal_h_weights=(.5, .5), normal_periodic=False, *, phase=None):
    values = []
    for component, region in zip(components, regions):
        value = plane_sample(state, component, axis, index, region)
        if phase is not None:
            value = phase.physical_plane(value, axis, index, region)
        if component.startswith('h') and normal_h_zero:
            value = value * 0.
        elif component.startswith('h'):
            below = normal_h_neighbor(index, getattr(state, component).shape[axis], normal_periodic)
            left = plane_sample(state, component, axis, below, region)
            if phase is not None:
                left = phase.physical_plane(left, axis, index - 1 if normal_periodic else below, region)
            value = ((left + value) * .5 if normal_h_weights == (.5, .5) else
                     left * normal_h_weights[0] + value * normal_h_weights[1])
        values.append(value)
    return tuple(values)


def flux(state, accumulators, metadata, dt, step):
    updated = []
    for accs, meta in zip(accumulators, metadata):
        meta, phase = _split_phase(meta)
        axis, index, freqs, components, regions, normal_h_zero, normal_h_weights, normal_periodic, *window = meta
        total, name, alpha = window or (1, 'rect', .5)
        samples = flux_samples(state, axis, index, tuple(c.name for c in components), regions,
                               normal_h_zero, normal_h_weights, normal_periodic, phase=phase)
        updated.append(tuple(accumulate(acc, sample, step, freqs, dt, component,
                                        total_steps=total, window=name, alpha=alpha)
                             for acc, sample, component in zip(accs, samples, components)))
    return updated


def plane_metadata(probes, *, phase=None):
    return tuple(_with_phase((field_channel(p.component), p.axis, p.index, p.freqs, p.region)
                             + (() if p.window == 'rect' else (p.total_steps, p.window, p.window_alpha)),
                             None if phase is None else phase._replace(image=p.image)) for p in probes)


def flux_metadata(monitors, *, window, phase=None):
    from rfx.probes.probes import _FLUX_COMPONENTS

    from .flux_weights import flux_regions
    return tuple(_with_phase(
        (m.axis, m.index, m.freqs, tuple(field_channel(c) for c in _FLUX_COMPONENTS[m.axis]),
         flux_regions(m), m.normal_h_zero, m.normal_h_weights, m.normal_periodic)
        + ((m.total_steps, m.window, m.window_alpha) if window else ()),
        None if phase is None else phase._replace(image=m.image))
        for m in monitors)


def validate_flux_prefix(sim, grid, plan, monitors):
    """Declared monitors precede the graded runner's waveguide witnesses."""
    import jax
    import numpy as np

    from rfx.model.graded_grid import NonUniformGrid
    count = len(sim._flux_monitors)
    owners = [o for o in plan.owners if o.kind == 'flux']
    if len(owners) != count or len(monitors) < count:
        raise ValueError(f'flux_plane:{min(len(owners), count)}: runner count mismatch')
    if not isinstance(grid, NonUniformGrid) or not count:
        return
    from rfx.runners.nonuniform import build_flux_monitor_cfgs_nu
    with jax.ensure_compile_time_eval():
        expected = build_flux_monitor_cfgs_nu(sim, grid, plan.time_base.record_length)
    from .flux_weights import flux_regions
    for i, (actual, ref) in enumerate(zip(monitors, expected)):
        keys = ('axis', 'index', 'normal_h_zero', 'normal_h_weights', 'normal_periodic', 'total_steps')
        if (any(getattr(actual, k) != getattr(ref, k) for k in keys)
                or flux_regions(actual) != flux_regions(ref)):
            raise ValueError(f'flux_plane:{i}: runner prefix mismatch')
        for key in ('freqs', 'window', 'window_alpha'):
            a, b = getattr(actual, key), getattr(ref, key)
            if (not any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves((a, b)))
                    and not np.array_equal(a, b)):
                raise ValueError(f'flux_plane:{i}: runner prefix mismatch')


def plan_accumulator_meta(plan, dtype, *, grid, dft_planes, flux_monitors, allow_flux_tail=False,
                          phase=None):
    """Compile boxes once, checking nodes and the runner-owned carry shapes."""
    from dataclasses import replace

    import numpy as np

    from rfx.probes.probes import _FLUX_COMPONENTS

    from .plan import _join_node_arrays, _plane_nodes, _traced, node_arrays

    def owners(kind, prefix, count, tail=False):
        selected = sorted((o for o in plan.owners if o.kind == kind),
                          key=lambda o: int(o.id.rsplit(':', 1)[1]))
        if len(selected) > count or (not tail and len(selected) != count):
            raise ValueError(f'{prefix}:{min(len(selected), count)}: runner count mismatch')
        for i, owner in enumerate(selected):
            if owner.id != f'{prefix}:{i}':
                raise ValueError(f'{owner.id}: owner order mismatch')
        return selected

    def check(owner, channel, acc):
        if channel.box is None:
            raise ValueError(f'{owner.id}: missing box')
        axis, index, region = channel.box
        axes = [a for a in range(3) if a != axis]
        lo, hi, low, high = region or (0, grid.shape[axes[0]], 0, grid.shape[axes[1]])
        if acc.shape != (len(owner.frequencies), hi-lo, high-low):
            raise ValueError(f'{owner.id}: carry shape mismatch')
        planes: tuple = ((index, 1.),)
        if owner.kind == 'flux' and channel.kind == 'H':
            zero, weights, periodic = owner.normal_h
            planes = (((index, 0.),) if zero else
                      ((normal_h_neighbor(index, grid.shape[axis], periodic), weights[0]),
                       (index, weights[1])))
        expanded = _join_node_arrays([
            replace(p, weight=np.full(len(p), weight))
            for plane, weight in planes
            for p in (_plane_nodes(grid, axis, plane, channel.name, region, with_area=False),)])
        actual = node_arrays(channel.nodes)
        weights = not (_traced(expanded.weight) or _traced(actual.weight))
        if (expanded.content_key() != actual.content_key()
                or not expanded.metrics_equal(actual, area=False)):
            raise ValueError(f'{owner.id}: box and nodes disagree')
        return axis, index, region

    planes, fluxes = [], []
    for owner, probe in zip(owners('dft_plane', 'dft_plane', len(dft_planes)), dft_planes):
        if len(owner.channels) != 1:
            raise ValueError(f'{owner.id}: expected one channel')
        channel = owner.channels[0]
        axis, index, region = check(owner, channel, probe.accumulator)
        planes.append(_with_phase((field_channel(channel.name), axis, index, owner.frequencies, region),
                                  None if phase is None else phase._replace(image=probe.image)))
    selected = owners('flux', 'flux_plane', len(flux_monitors), allow_flux_tail)
    for owner, monitor in zip(selected, flux_monitors):
        if len(owner.channels) != 4 or owner.normal_h is None:
            raise ValueError(f'{owner.id}: expected four channels and normal H metadata')
        boxes = [check(owner, c, a) for c, a in zip(owner.channels, monitor[:4])]
        axis, index, _ = boxes[0]
        if (any(box[:2] != (axis, index) for box in boxes)
                or tuple(c.name for c in owner.channels) != _FLUX_COMPONENTS[axis]):
            raise ValueError(f'{owner.id}: inconsistent flux channels')
        fluxes.append(_with_phase(
            (axis, index, owner.frequencies, tuple(field_channel(c.name) for c in owner.channels),
             tuple(box[2] for box in boxes), *owner.normal_h,
             plan.time_base.record_length, owner.dft_window, owner.dft_window_alpha),
            None if phase is None else phase._replace(image=monitor.image)))
    return tuple(planes), tuple(fluxes) + flux_metadata(flux_monitors[len(selected):], window=True,
                                                      phase=phase)


def plan_monitor_objects(plan, grid):
    """Compile retained monitors after checking their expanded stencils."""
    import jax.numpy as jnp
    import numpy as np

    from .monitors import current_moment_owner, ntff_owner
    from .plan import _traced, node_arrays

    def bits(a, b):
        if a is None or b is None:
            return a is b
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

    def channels_equal(actual, expected):
        for a in actual:
            b = next(expected, None)
            if b is None:
                return False
            keys = ('name', 'kind', 'sample_stage', 'slot_offset', 'e_time_offset', 'h_time_offset', 'box')
            if any(getattr(a, k) != getattr(b, k) for k in keys):
                return False
            if node_arrays(a.nodes) != node_arrays(b.nodes):
                return False
            del b
        return next(expected, None) is None

    objects: list = []
    for kind, name, expand in (('ntff', 'ntff_box:0', ntff_owner),
                               ('current_moment', 'current_moment:0', current_moment_owner)):
        owners = [o for o in plan.owners if o.kind == kind]
        if len(owners) > 1 or (owners and owners[0].id != name):
            raise ValueError(f'{name}: owner count or identity mismatch')
        if not owners or owners[0].availability.startswith('unavailable:'):
            objects.append(None)
            continue
        owner = owners[0]
        source = owner.source
        if source is None:
            raise ValueError(f'{name}: missing source')
        if not channels_equal(owner.channels, expand(grid, source, channels_only=True)):
            raise ValueError(f'{name}: source and channels disagree')
        if _traced(owner.frequencies):
            if kind == 'current_moment':
                source = source._replace(freqs=jnp.asarray(owner.frequencies, dtype=source.freqs.dtype))
        elif not _traced(source.freqs) and not bits(owner.frequencies, source.freqs):
            raise ValueError(f'{name}: source and frequencies disagree')
        objects.append(source)
    return tuple(objects)


def validate_monitor_presence(compiled, runner):
    for name, actual, expected in zip(('ntff_box:0', 'current_moment:0'), compiled, runner):
        if (actual is None) != (expected is None):
            raise ValueError(f'{name}: runner presence mismatch')


def validate_monitor_carries(box, monitor, carry):
    """Check the runner's buffers against the objects the step will read."""
    if box is not None:
        nf = len(box.freqs)
        ni, nj, nk = box.i_hi-box.i_lo, box.j_hi-box.j_lo, box.k_hi-box.k_lo
        shapes = ((nf, nj, nk, 4),)*2 + ((nf, ni, nk, 4),)*2 + ((nf, ni, nj, 4),)*2
        data = carry.get('ntff')
        if data is None or tuple(a.shape for a in data[:12]) != shapes*2:
            raise ValueError('ntff_box:0: carry shape mismatch')
        expected = None if box.witness is None else (box.witness.n_steps, len(box.witness.declaration.bins), len(box.witness.declaration.directions), 2)
        actual = None if data.witness_channels is None else data.witness_channels.shape
        if actual != expected:
            raise ValueError('ntff_box:0: witness carry shape mismatch')
    if monitor is not None:
        shape = (len(monitor.freqs), monitor.n_blocks, 3, monitor.n_weights)
        data = carry.get('current_moments')
        if data is None or tuple(a.shape for a in data) != (shape, shape):
            raise ValueError('current_moment:0: carry shape mismatch')
