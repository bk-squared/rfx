"""Concrete NTFF projection records and their source-free model-tail witness.

A finite record cannot detect a weak high-Q mode below the identification
noise floor in both windows. A witnessed model tail is not a mathematical
bound on the true continuation. Directions refer to the sampled angular grid.
"""
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from rfx._internal._precision import HIGHEST
from rfx.errors import RfxRefusal


class WitnessMemoryRefused(RfxRefusal):
    """The check would need more memory than the limit; ``fewer_outputs_help`` when its records are the reason."""

    def __init__(self, message, *, needed_bytes, fewer_outputs_help):
        super().__init__(message)
        self.needed_bytes, self.fewer_outputs_help = needed_bytes, fewer_outputs_help

    def __reduce__(self):
        return _restore_refusal, (str(self), self.needed_bytes, self.fewer_outputs_help)


def _restore_refusal(message, needed_bytes, fewer_outputs_help):
    return WitnessMemoryRefused(message, needed_bytes=needed_bytes, fewer_outputs_help=fewer_outputs_help)


@dataclass(frozen=True)
class NTFFWitness:
    """Bins (indices into box.freqs) and (theta, phi) directions in radians."""

    bins: tuple[int, ...]
    directions: tuple[tuple[float, float], ...]

    def __post_init__(self):
        from rfx._traced_inputs import admit_traced_inputs
        admit_traced_inputs("NTFFWitness", vars(self))


@dataclass
class ProjectionPlan:
    declaration: NTFFWitness
    dt: float
    n_steps: int
    freq_max: float
    source_end: int | None
    echo_bound: object
    known_drives: tuple
    identify_memory_bound_bytes: float = field(kw_only=True)
    pencil_parameter: float = field(kw_only=True)
    reason: str = ''
    weights: tuple = ()
    memory: dict = field(default_factory=dict)


def _stage_bytes(n, shape, pencil_parameter, rank=None):
    from rfx.ringdown._pencil import _check_identification_memory, IdentificationMemoryRefused

    try:
        _check_identification_memory(n, shape, r=rank,
            bound=np.finfo(float).tiny, pencil_parameter=pencil_parameter)
    except IdentificationMemoryRefused as exc:
        return int(np.ceil(exc.needed_bytes))
    return 0


def _judging_bytes(n_steps, channels, itemsize, windows, drives, *, subtracted, face_cells=0):
    """``(held, fit, passing)``: arrays of judging one bin, beside its records, weights and pencil stages.

    ``held`` is the complex128 working copy, alive throughout, and the drives. ``fit`` is the detrended window with its
    thinned or rescaled copy, alive with a stage. ``passing`` is the largest of what comes and goes without a stage:
    the subtracted record, one block of the replay, the terms of one direction on the largest face, the drives in
    float64, the scale of the record, the filter cascade and the spectrum of the window.
    """
    from rfx.measurement.ringdown_tail import DFT_CHUNK

    longest = max((steps for steps, _ in windows), default=0)
    filters = max((sum(20*q + 1 for q in factors) for _, factors in windows), default=0)
    block = min(DFT_CHUNK, n_steps)
    held = 16*n_steps*channels + sum(drive.nbytes for drive in drives)
    fit = 32*longest*channels
    passing = max(itemsize*n_steps*channels if subtracted else 0,
                  block*max(40, 24 + 16*channels),
                  18*itemsize*face_cells,
                  18*n_steps + 48*block if drives else 0,
                  26*n_steps*channels,
                  16*longest*channels + 48*(longest + filters)*(channels + 1))
    return held, fit, passing


def prepare_projection(box, grid, declaration, n_steps, *, freq_max, source_end=None,
                       known_drives=(), echo_bound=None, reason='', field_dtype=jnp.float32,
                       identify_memory_bound_bytes, pencil_parameter, records=1, slab_storage=None):
    """Admit storage, weights and both identification stages before stepping.

    ``records`` counts the runs whose records are held at once when the far
    field is judged: two where a reference run is subtracted.

    Low-level callers supply source-end evidence from the source collector;
    an absent source end or realized echo bound explicitly refuses judgement.
    """
    from rfx.measurement.farfield import ntff_accum_dtype
    from rfx.measurement import matrix_pencil as mp
    from rfx.measurement.record_end import window_starts
    bins = np.asarray(declaration.bins)
    directions = np.asarray(declaration.directions, dtype=float)
    if (bins.ndim != 1 or not bins.size or not np.issubdtype(bins.dtype, np.integer)
            or len(set(bins.tolist())) != len(bins) or np.any(bins < 0)
            or np.any(bins >= len(box.freqs))):
        raise ValueError('ntff:witness-bins: declare unique box frequency indices')
    if (directions.ndim != 2 or directions.shape[1] != 2 or not len(directions)
            or not np.isfinite(directions).all() or len(np.unique(directions, axis=0)) != len(directions)):
        raise ValueError('ntff:witness-directions: declare finite unique (theta, phi) pairs')
    if not box.face_centre:
        raise RfxRefusal('ntff:witness-collocation: face-centre collocation required')
    if int(n_steps) != n_steps or n_steps < 1:
        raise ValueError('ntff:witness-record: positive integer n_steps required')
    nf, nd = len(bins), len(directions)
    faces = ((box.i_hi-box.i_lo)*(box.j_hi-box.j_lo), (box.i_hi-box.i_lo)*(box.k_hi-box.k_lo),
             (box.j_hi-box.j_lo)*(box.k_hi-box.k_lo))
    A = 2 * sum(faces)
    itemsize = np.dtype(ntff_accum_dtype(field_dtype)).itemsize
    storage = int(2 * nf * nd * n_steps * itemsize) * records
    weights = int(A * nf * nd * 4 * 2 * itemsize)
    resident = storage + weights
    bound = identify_memory_bound_bytes
    memory: dict[str, object] = dict(record_bytes=storage, projection_bytes=weights, bound_bytes=bound)
    if resident > bound:
        raise WitnessMemoryRefused(f'ntff:witness-memory: record={storage} projection={weights} '
                                   f'total={resident} > IDENTIFY_MEMORY_BOUND_BYTES={bound}',
                                   needed_bytes=resident, fewer_outputs_help=nf > 1 and resident/nf <= bound)
    start, check_start = window_starts(n_steps, int(source_end or 0))
    check_stop = n_steps if check_start != start else start + round(.9*(n_steps-start))
    stages: list[int] = []
    windows = []
    for lo, hi in ((start, n_steps), (check_start, check_stop)):
        nw = hi-lo
        if nw < 10:
            continue
        factors, length = mp._decimation_plan(nw, float(grid.dt), freq_max, 'auto', pencil_parameter=pencil_parameter)
        windows.append((nw, factors))
        columns = mp._pencil_columns(length, pencil_parameter)
        rank = min(length-columns, 2*nd*columns)
        stages.extend((_stage_bytes(nw, (length, 2*nd), pencil_parameter),
                       _stage_bytes(nw, (length, 2*nd), pencil_parameter, rank)))
    memory['identification_stage_bytes'] = stages
    from rfx.measurement._ntff_projection import setup_bytes, projection_weights
    setup = setup_bytes(box, grid, nf, nd, itemsize)
    memory['setup_workspace_bytes'] = setup
    drives = tuple(np.asarray(drive) for drive in known_drives)
    held, fit, passing = _judging_bytes(int(n_steps), 2*nd, itemsize, windows, drives, subtracted=records > 1,
                                         face_cells=max(faces))
    judging = held + max(passing, fit + max(stages, default=0))
    memory['judging_bytes'], memory['fit_bytes'] = held, fit
    kept, building = resident, weights + setup
    if slab_storage is not None:
        slab_cells, peer_cells = slab_storage
        ranks = len(slab_cells)
        packed = ranks * max(slab_cells) * nf * nd * 8 * itemsize
        padded = ((n_steps + ranks - 1) // ranks) * ranks * nf * nd * 2 * itemsize
        exchange = ranks * (3 * ranks * peer_cells * 4 * (itemsize // 2) + 2 * 6 * nf * nd * 2 * itemsize)
        memory.update(packed_projection_bytes=packed, padded_record_bytes=padded, exchange_bytes=exchange)
        kept = max(resident, packed + 2 * padded)
        building = max(building, weights + 2 * packed, packed + padded + exchange)
    peak = max(building, kept + judging)
    memory['peak_bytes'] = peak
    if peak > bound:
        raise WitnessMemoryRefused(f'ntff:witness-memory: record={storage} projection={weights} '
                                   f'setup_workspace={setup} judging={held + max(passing, fit)} '
                                   f'identification_stages={stages} total={peak} '
                                   f'> IDENTIFY_MEMORY_BOUND_BYTES={bound}',
                                   needed_bytes=peak, fewer_outputs_help=nf > 1 and kept/nf + judging <= bound)
    projected = projection_weights(box, grid, bins, directions, ntff_accum_dtype(field_dtype),
                                   host=slab_storage is not None)
    plan = ProjectionPlan(declaration, float(grid.dt), int(n_steps), float(freq_max),
                          source_end, echo_bound, drives, reason, projected, memory,
                          identify_memory_bound_bytes=identify_memory_bound_bytes,
                          pencil_parameter=pencil_parameter)
    return box._replace(witness=plan)


def project_face(weights, samples):
    return jnp.einsum('fdscp,sc->fdp', weights, samples.reshape(-1, 4), precision=HIGHEST)


def allocate_projection(plan, dtype):
    return jnp.zeros((plan.n_steps, len(plan.declaration.bins),
                      len(plan.declaration.directions), 2), dtype=dtype)


def _size_of_terms(runs, plan, k, bin_index):
    """Sum of the magnitudes added for each component: face terms of the far field, and steps of its record.

    The rounding of a sum follows this size, not the size of the sum, which is small near a null of the pattern.
    """
    faces = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')
    size = np.zeros((len(plan.declaration.directions), 2))
    for run in runs:
        size += plan.dt * np.abs(np.asarray(run.witness_channels)[:, k]).sum(axis=0, dtype=float)
        for weights, name in zip(plan.weights, faces):
            spectrum = jnp.abs(getattr(run, name)[bin_index].reshape(-1, 4))
            for d in range(len(size)):
                size[d] += np.asarray(jnp.einsum('scp,sc->p', jnp.abs(weights[k, d]), spectrum, precision=HIGHEST))
    return size


def judge_far_field(ff, data, plan, *, reference=None):
    """Judge each declared output with the conditional in-band model bound.

    ``reference`` is the record of a run that ``ff`` already has subtracted;
    it is taken off one bin at a time.

    The record and the far field add the same samples in two orders, so they
    may differ by rounding. In single precision that was at most 4.4 units in
    the last place of the size of the terms in the band of the pulse, and more
    where the pulse is weak. Up to 16 units count as rounding: they refuse only
    a direction of which they are more than 1e-3. A larger difference refuses
    the frequency.

    The larger component tail from the two windows is propagated through
    power and grid-peak directivity. Hidden modes remain unobservable.
    """
    from rfx.measurement.record_end import with_echo_bound, drive_tail_share
    from rfx.measurement.ringdown_tail import plain_dft
    from rfx.measurement.ntff_model_tail import model_tail, verdict
    from rfx.measurement._radiated_power import _phi_weights, integrate_radiated_power
    from rfx.measurement.farfield import ETA_0

    rows = []
    directions = plan.declaration.directions
    channels = np.asarray(data.witness_channels)
    resident = sum(plan.memory.get(name, 0) for name in
                   ('record_bytes', 'projection_bytes', 'judging_bytes', 'fit_bytes'))
    for k, bin_index in enumerate(plan.declaration.bins):
        frequency = float(np.asarray(ff.freqs)[bin_index])
        row = dict(bin_index=bin_index, frequency_hz=frequency,
                   E=[], power=dict(status='cannot judge', reason='ntff:witness-full-grid'),
                   directivity=dict(status='cannot judge', reason='ntff:witness-full-grid'))
        rows.append(row)
        reason = plan.reason
        if plan.source_end is None:
            reason = reason or 'ntff:witness-source-end unavailable'
        if plan.echo_bound is None:
            reason = reason or 'ntff:witness-echo-bound unavailable'
        selected: list = []
        indices: list[tuple[int, int] | None] = []
        for theta, phi in directions:
            ti, pi = np.flatnonzero(np.asarray(ff.theta) == theta), np.flatnonzero(np.asarray(ff.phi) == phi)
            if not len(ti) or not len(pi):
                selected.append([np.nan, np.nan])
                indices.append(None)
            else:
                indices.append((int(ti[0]), int(pi[0])))
                selected.append([ff.E_theta[bin_index, ti[0], pi[0]], ff.E_phi[bin_index, ti[0], pi[0]]])
        values = np.asarray(selected)
        y = channels[:, k].reshape(len(channels), -1)
        if reference is not None:
            y = y - np.asarray(reference.witness_channels)[:, k].reshape(y.shape)
        y = y.astype(np.complex128)
        replay = plain_dft(y, plan.dt, [frequency])[0].reshape(-1, 2)
        rel, floor = (1e-10, 1e-12) if channels.dtype == np.complex128 else (1e-5, 1e-7)
        limit = rel * np.linalg.norm(values, axis=1, keepdims=True) + floor * np.max(abs(values))
        finite = np.isfinite(y).all() and np.isfinite(values).all()
        off = abs(replay-values)
        rounded = np.zeros(len(values), dtype=bool)
        if finite and channels.dtype != np.complex128 and np.any(off > limit):
            runs = (data,) if reference is None else (data, reference)
            rounding = 16 * 2.**-24 * _size_of_terms(runs, plan, k, bin_index)
            usable = np.maximum(limit, 1e-3 * np.linalg.norm(values, axis=1, keepdims=True))
            limit = np.maximum(limit, rounding)
            rounded = np.any(off > usable, axis=1)
        if not finite:
            reason = reason or 'ntff:witness-nonfinite-or-unrequested-direction'
        elif np.any(off > limit):
            reason = reason or 'ntff:witness-reproduction'
        if not reason:
            share = drive_tail_share(plan.known_drives, plan.dt, len(y), [frequency])
            if not np.isfinite(share).all() or np.any(share > 1e-6):
                reason = 'ntff:witness-drive-tail-share'
        tails = np.full(values.shape, np.inf)
        detail = {}
        if not reason:
            detail = model_tail(y, plan.dt, plan.source_end, frequency,
                                freq_max=plan.freq_max, denominator=abs(values).reshape(-1),
                                identify_memory_bound_bytes=plan.identify_memory_bound_bytes - resident,
                                pencil_parameter=plan.pencil_parameter)
            _, detail = with_echo_bound(None, {**detail, 'status': 'pass'}, plan.echo_bound, plan.dt)
            if detail.get('echo_bound_refused'):
                reason = 'ntff:witness-echo: ' + detail.get('reason', '')
            elif detail['reasons']:
                reason = '; '.join(detail['reasons'])
            tails = detail['bound'].reshape(-1, 2)
        norm = np.linalg.norm(values, axis=1)
        b = np.linalg.norm(tails, axis=1) + np.where(rounded, np.linalg.norm(off, axis=1), 0.)
        for d, direction in enumerate(directions):
            why = reason
            if norm[d] < 1e-6 * np.max(norm) or norm[d] == 0:
                why = why or 'ntff:witness-absolute-floor'
            if rounded[d]:
                why = why or 'ntff:witness-rounding exceeds 1e-3 of the field in this direction'
            if not np.isfinite(b[d]):
                why = why or 'ntff:witness-nonfinite-tail'
            if b[d] > 1e-2 * norm[d]:
                why = why or 'ntff:witness-E-tail exceeds 1e-2'
            row['E'].append(dict(direction=direction, status='cannot judge' if why else 'witnessed',
                                 reason=why, bound=float(b[d]), amplitude=float(norm[d]),
                                 n_clamped=detail.get('n_clamped', 0),
                                 verdict=verdict(b[d], norm[d], detail, why)))
        row['identification'] = detail
        full = (len(indices) == len(ff.theta)*len(ff.phi) and None not in indices
                and len(set(indices)) == len(indices))
        if not full:
            continue
        try:
            integrate_radiated_power(np.ones((1, len(ff.theta), len(ff.phi))), ff.theta, ff.phi)
        except ValueError:
            continue
        weights = (np.gradient(ff.theta)*np.sin(ff.theta))[:, None] * _phi_weights(ff.phi)[None, :]
        weights = np.array([weights[index] for index in indices]) / (2*ETA_0)
        power = float(np.sum(weights * norm**2))
        bp = float(np.sum(abs(weights)*(2*norm*b+b*b)))
        why = reason
        if not np.isfinite(bp) or power <= 0 or bp > .0201*power:
            why = why or 'ntff:witness-power-tail exceeds 2.01e-2 or nonpositive power'
        row['power'] = dict(status='cannot judge' if why else 'witnessed', reason=why,
                            value=power, bound=bp)
        why = reason
        interval = [float('nan'), float('nan')]
        if power-bp > 0 and np.isfinite(bp):
            lower = 4*np.pi*np.max(np.maximum(norm-b, 0)**2)/(2*ETA_0*(power+bp))
            upper = 4*np.pi*np.max((norm+b)**2)/(2*ETA_0*(power-bp))
            nominal = 10*np.log10(4*np.pi*np.max(norm**2)/(2*ETA_0*power))
            with np.errstate(divide='ignore'):
                interval = [float(10*np.log10(lower)), float(10*np.log10(upper))]
            if not np.isfinite(interval).all() or max(abs(np.asarray(interval)-nominal)) > .175:
                why = why or 'ntff:witness-directivity interval exceeds 0.175 dB'
        else:
            why = why or 'ntff:witness-directivity nonpositive lower power'
        row['directivity'] = dict(status='cannot judge' if why else 'witnessed',
                                  reason=why, interval_dbi=interval)
        row['power']['verdict'] = verdict(bp, power, detail, row['power']['reason'])
        direction_value = 4*np.pi*np.max(norm**2)/(2*ETA_0*power) if power > 0 else float('nan')
        direction_bound = (max(abs(lower-direction_value), abs(upper-direction_value))
                           if not why else float('inf'))
        row['directivity']['verdict'] = verdict(direction_bound, direction_value, detail, why)
        for output in ('power', 'directivity'):
            row[output]['n_clamped'] = detail.get('n_clamped', 0)
    for row in rows:
        for output in ('power', 'directivity'):
            entry = row[output]
            entry.setdefault('verdict', 'cannot judge: ' + entry['reason'])
    return dict(bins=rows, memory=plan.memory,
                limitation='Finite records cannot detect modes below the identification noise floor in both windows.')


def prepare_for_run(sim, box, grid, n_steps, *, materials, debye, lorentz,
                    smoothing, field_dtype, identify_memory_bound_bytes, pencil_parameter, slab_storage=None):
    """Connect concrete runners to admission, the drive end and the drive beyond the record."""
    declaration = getattr(sim, '_ntff_witness', None)
    if declaration is None:
        return box
    from rfx.sources.sources import SinSquaredPulse, GaussianPulse
    from rfx.measurement.echo_bound import runner_echo_bound
    from rfx.measurement.record_end import injection_end
    entries = tuple(sim._ports)
    reason = ''
    if (sim._tfsf is not None or sim._waveguide_ports or sim._msl_ports
            or sim._coaxial_ports or getattr(sim, '_floquet_ports', ())):
        reason = 'ntff:witness-compact-support: source family has no native compact-support evidence'
    if any(not callable(entry.waveform) for entry in entries):
        reason = 'ntff:witness-compact-support: port without a sampled waveform'
    if any(type(entry.waveform) not in (SinSquaredPulse, GaussianPulse) for entry in entries):
        reason = 'ntff:witness-compact-support: waveform without an analytic end'
    end = None
    drives = ()
    if not reason:
        analytic_end = max((entry.waveform.duration for entry in entries
                            if isinstance(entry.waveform, SinSquaredPulse)), default=0.)
        injected = injection_end(n_steps, grid.dt, sim=sim, grid=grid)
        if injected is None:
            reason = 'ntff:witness-source-end unavailable'
        else:
            end = max(int(np.ceil(analytic_end/float(grid.dt))), int(injected))
            gaussian_end = max((int(np.ceil(_gaussian_end(entry.waveform)/float(grid.dt)))
                                + int(injected) for entry in entries
                                if type(entry.waveform) is GaussianPulse), default=0)
            end = max(end, gaussian_end)
            if end >= n_steps:
                reason = 'ntff:witness-source-end: drive ends outside record'
            drives = tuple(np.asarray(entry.waveform(jnp.arange(2*n_steps)*grid.dt))
                           for entry in entries)
    bound = runner_echo_bound(sim, grid, materials, freqs=np.asarray(box.freqs),
                             debye=debye, lorentz=lorentz, smoothing=smoothing)
    return prepare_projection(box, grid, declaration, n_steps, freq_max=sim._freq_max,
                              source_end=end, known_drives=drives, echo_bound=bound,
                              reason=reason, field_dtype=field_dtype, slab_storage=slab_storage,
                              identify_memory_bound_bytes=identify_memory_bound_bytes,
                              pencil_parameter=pencil_parameter)


def _gaussian_bound(waveform, t):
    """Bound the differentiated Gaussian and its zero-integral correction.

    For t >= t0 + 2 tau, x >= 2 and u >= c + 2 >= 4.5.
    The first derivative has sign 1 - 2 x**2 < 0. Each correction
    monomial u**k exp(-u**2), k=0,...,3, has derivative with
    sign k - 2 u**2 < 0; all its coefficients are nonnegative.
    Thus both terms decrease and the bound covers every later time.
    """
    c = waveform.cutoff
    u = np.asarray(t)/waveform.tau
    x = (np.asarray(t)-waveform.t0)/waveform.tau
    return abs(waveform.amplitude)*(2*abs(x)*np.exp(-x*x)
        + np.exp(-c*c-u*u)*(2*c + abs(4*c*c-2)*u + 4*c*u*u + 4*c*c*u**3))


def _gaussian_end(waveform):
    """Locate the first bound crossing, retaining the conservative bracket end."""
    lo = waveform.t0 + 2*waveform.tau
    hi = lo
    threshold = 1e-16 * .858 * abs(waveform.amplitude)
    while _gaussian_bound(waveform, hi) > threshold:
        hi += waveform.tau
    for _ in range(64):
        mid = (lo+hi)/2
        if _gaussian_bound(waveform, mid) > threshold:
            lo = mid
        else:
            hi = mid
    return hi
