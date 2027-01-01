"""Fixed predeclared records: one/two/three devices and equal run/forward requests."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.ringdown import gradient_witness
from tests._multi_device_scene import host_devices
from tests._x64_compat import enable_x64
from tests._multidevice_ringdown import (scene, record_length, evaluate, compare, paired_poles,
    legacy_step, preserved_outputs, observable_tail, passing_tail, fixture_permittivity, BINS)

pytestmark = pytest.mark.distributed


def report_parity(a, b):
    assert a is not None and b is not None
    assert a.completed and b.completed, (a, b)
    assert a.ok and b.ok, (a, b)
    for field in ('rank', 'n_kept', 'n_growing_discarded', 'n_invalid', 'n_guard_dropped',
                  'short_rank', 'short_n_kept', 'long_rank', 'long_n_kept',
                  'window_steps', 'short_window_steps', 'long_window_steps', 'identification_channels'):
        assert getattr(a, field) == getattr(b, field), field

    def poles(report):
        return np.array([-p.decay_per_s + 2j*np.pi*p.f_hz for p in report.poles])

    paired_poles(poles(a), poles(b))
    for name in ('tail_share', 'slowest_decay_over_window', 'discarded_growth_max', 's_accumulator_roundoff'):
        aa, bb = getattr(a, name), getattr(b, name)
        assert (aa is None) == (bb is None)
        if aa is not None:
            compare(aa, bb)
    wa, wb = {w.name: w for w in a.witnesses}, {w.name: w for w in b.witnesses}
    extra = wa.keys() ^ wb.keys()
    assert extra in (set(), {'traced', 'consistency'}), extra
    for side in (wa, wb):
        for name in extra & side.keys():
            w = side[name]
            unformed = name == 'consistency' and not w.judged and w.note == 'not formed: no port accumulator to compare against'
            assert unformed or (w.judged and w.ok), w
    for name in wa.keys() & wb.keys():
        assert (wa[name].judged, wa[name].ok) == (wb[name].judged, wb[name].ok), name
        compare(wa[name].value, wb[name].value)
    assert {'WE', 'W2'} <= wa.keys() & wb.keys()
    assert wa['WE'].judged and wb['WE'].judged


def tail_parity(a, b):
    assert a is not None and b is not None
    for name in ('status', 'status_per_entry'):
        compare(a.get(name), b.get(name))
    passing_tail(a)
    passing_tail(b)
    for name in ('share_per_bin', 'error_per_bin', 'record_end_error_per_bin',
                 'record_end_error_per_entry', 'record_end_error_second_per_entry',
                 'record_end_floor_per_bin', 'kappa_per_bin'):
        aa, bb = a.get(name), b.get(name)
        assert (aa is None) == (bb is None), name
        if aa is not None:
            compare(aa, bb)


def parity(a, b, *, n_user, forward_pair=False):
    if n_user:
        compare(a.time_series[:, :n_user], b.time_series[:, :n_user], ulps=True)
    preserved_outputs(a, b)
    ra, rb = a.ringdown, b.ringdown
    assert (ra.s_params is None) == (rb.s_params is None)
    compare(ra.probe_spectra if ra.s_params is None else ra.s_params,
            rb.probe_spectra if rb.s_params is None else rb.s_params)
    report_parity(ra.report, rb.report)
    if forward_pair:
        np.testing.assert_array_equal(ra._status, rb._status)
        for mask in ('pole_mask', 'pole_mask_long'):
            np.testing.assert_array_equal(getattr(ra, mask), getattr(rb, mask))
        for poles, mask in (('poles', 'pole_mask'), ('poles_long', 'pole_mask_long')):
            paired_poles(np.asarray(getattr(ra, poles))[np.asarray(getattr(ra, mask)) == 1],
                         np.asarray(getattr(rb, poles))[np.asarray(getattr(rb, mask)) == 1])


@pytest.mark.parametrize('user,ntff,path,device_count', [
    (user, ntff, path, count) for count in (2, 3) for path in ('graded', 'uniform', 'legacy')
    for user, ntff in ((True, False), (False, False), (True, True)) if count == 3 or ntff or not user])
def test_completion(path, user, ntff, device_count, monkeypatch):
    devices = host_devices(device_count)
    if path == 'legacy':
        legacy_step(monkeypatch)
        if ntff:
            from rfx.stepping import slab_graded_legacy_loop as legacy
            original = legacy.run_graded_legacy_slab_loop
            observed = []
            def capture_surface(**kwargs):
                observed.append(kwargs['ntff'] is not None)
                return original(**kwargs)
            monkeypatch.setattr(legacy, 'run_graded_legacy_slab_loop', capture_surface)
    n = record_length(path)
    n_probes = 2 if user and path == 'legacy' else int(user)
    from rfx import ringdown as rd
    from rfx.measurement.record_end import source_end_step
    from rfx.sources._sampling import field_time_step
    raw_channels, models = [], {}
    finish_run, finish_forward = rd.RingdownRun._finish, rd.RingdownForward._finish_forward
    two_window, early_start = rd.two_window_witness, rd.early_start_witness
    def capture(plan, result, n_user):
        raw = np.asarray(result.time_series)
        if plan.probe_mode:
            channels = raw[:, [n_user + c for c in plan._identification_columns()]]
        else:
            pms, e, h = plan._rebuild_inputs(result, raw, n_user)
            channels = plan._append_identification(rd._rebuild_channels(plan.lane, pms, e, h), raw, n_user)
        raw_channels.append(channels)
    def run_finish(plan, result, n_user):
        capture(plan, result, n_user)
        return finish_run(plan, result, n_user)
    def forward_finish(plan, result, n_user):
        capture(plan, result, n_user)
        return finish_forward(plan, result, n_user)
    def capture_two_window(*args, **kwargs):
        witness = two_window(*args, **kwargs)
        assert 'main' not in models
        models.update(main=witness.model, short=witness.model_short)
        return witness
    def capture_early_start(*args, **kwargs):
        witness = early_start(*args, **kwargs)
        assert 'early' not in models
        models['early'] = witness.model_long
        return witness
    monkeypatch.setattr(rd.RingdownRun, '_finish', run_finish)
    monkeypatch.setattr(rd.RingdownForward, '_finish_forward', forward_finish)
    monkeypatch.setattr(rd, 'two_window_witness', capture_two_window)
    monkeypatch.setattr(rd, 'early_start_witness', capture_early_start)
    results, tails, fits = {}, {}, {}
    for entry in ('run', 'forward'):
        for count, selected in ((1, None), (device_count, devices)):
            sim, _, spec, _, _ = scene(path, user=user, ntff=ntff)
            if n_probes == 2:
                sim.add_probe(*spec.identification_probes[-1])
            result = evaluate(sim, path, entry, n, selected, spec=spec)
            if n_probes == 2:
                assert result.time_series.shape == (n, 2)
                assert not np.array_equal(result.time_series[:, 0], result.time_series[:, 1])
            assert result.ringdown.report.ok, result.ringdown.report
            results[entry, count] = result
            end = source_end_step([(sim._ports[0].waveform, 0.)], n, field_time_step(result.dt, sim._precision))
            assert end is not None
            lengths = dict(main=n-round(.5*n), short=round(.9*n)-round(.5*n), early=n-round(.25*n))
            assert {role: m.n_window for role, m in models.items()} == lengths
            fits[entry, count] = models.copy()
            models.clear()
            tail = observable_tail(result, raw_channels[-1], end, spec.identification_probes)
            passing_tail(tail)
            tails[entry, count] = tail
            ordinary = evaluate(sim, path, entry, n, selected)
            compare(ordinary.time_series, result.time_series, ulps=True)
            preserved_outputs(ordinary, result)
            if ntff:
                for field in result.ntff_box._fields:
                    if field == 'freqs':
                        compare(ordinary.ntff_box.freqs, result.ntff_box.freqs)
                    else:
                        assert getattr(result.ntff_box, field) == getattr(ordinary.ntff_box, field)
                aa, structure = jax.tree.flatten(ordinary.ntff_data)
                bb, other = jax.tree.flatten(result.ntff_data)
                assert structure == other
                for ref, candidate in zip(aa, bb, strict=True):
                    compare(ref, candidate)
        parity(results[entry, 1], results[entry, device_count], n_user=n_probes, forward_pair=entry == 'forward')
        tail_parity(tails[entry, 1], tails[entry, device_count])
        for role, reference in fits[entry, 1].items():
            candidate = fits[entry, device_count][role]
            assert (reference.rank, reference.n_invalid, reference.n_guard_dropped, reference.n_growing_discarded) == (candidate.rank, candidate.n_invalid, candidate.n_guard_dropped, candidate.n_growing_discarded)
            paired_poles(reference.s, candidate.s)
            paired_poles(reference.s_growing, candidate.s_growing)
    for count in (1, device_count):
        parity(results['run', count], results['forward', count], n_user=n_probes)
        tail_parity(tails['run', count], tails['forward', count])
    if ntff:
        if path == 'legacy':
            assert observed == [True] * 4
        for entry in ('run', 'forward'):
            aa, structure = jax.tree.flatten(results[entry, 1].ntff_data)
            bb, other = jax.tree.flatten(results[entry, device_count].ntff_data)
            assert structure == other
            assert len(bb) == 12
            for face in bb[:6]:
                assert np.isfinite(face).all() and np.any(face)
            for ref, candidate in zip(aa, bb, strict=True):
                compare(ref, candidate)
        for count in (1, device_count):
            for run_face, forward_face in zip(results['run', count].ntff_data,
                                              results['forward', count].ntff_data, strict=True):
                compare(run_face, forward_face)


@pytest.mark.parametrize('device_count', [None, 1, 2, 3], ids=['serial', 'slab1', 'slab2', 'slab3'])
def test_uniform_forward_snapshot_with_ringdown(device_count):
    from rfx import SnapshotSpec

    devices = None if device_count is None else host_devices(device_count)
    sim, grid, spec, _, _ = scene('uniform')
    n = record_length('uniform')
    snapshot = SnapshotSpec(interval=n // 4, components=('ez', 'hy'),
                            slice_axis=1, slice_index=grid.ny // 2)
    frames = evaluate(sim, 'uniform', 'forward', n, devices, snapshot=snapshot)
    completion = evaluate(sim, 'uniform', 'forward', n, devices, spec=spec)
    joined = evaluate(sim, 'uniform', 'forward', n, devices, spec=spec, snapshot=snapshot)

    assert set(joined.snapshots) == set(joined.snapshot_axes) == set(snapshot.components)
    for component in snapshot.components:
        expected = np.asarray(frames.snapshots[component])
        actual = np.asarray(joined.snapshots[component])
        assert expected.shape[0] == n // snapshot.interval
        assert np.isfinite(expected).all() and np.any(expected)
        for ref, frame in zip(expected, actual, strict=True):
            compare(ref, frame, ulps=True, whole=True)
        np.testing.assert_equal(vars(joined.snapshot_axes[component]),
                                vars(frames.snapshot_axes[component]))

    parity(completion, joined, n_user=1, forward_pair=True)
    np.testing.assert_array_equal(completion.ringdown.freqs, joined.ringdown.freqs)
    for name in ('s_params', 's_params_long'):
        assert np.isfinite(getattr(joined.ringdown, name)).all()
    compare(completion.ringdown.s_params_long, joined.ringdown.s_params_long)


@pytest.mark.parametrize('device_count', [2, 3])
def test_uniform_forward_completes_with_a_permittivity_override(device_count):
    sim, grid, spec, _, _ = scene('uniform')
    n = record_length('uniform')
    eps = jnp.full(grid.shape, 1.3, jnp.float32)
    plain, one, several = (evaluate(sim, 'uniform', 'forward', n, devices, spec=spec, eps_override=e)
                           for devices, e in ((None, None), (None, eps), (host_devices(device_count), eps)))
    assert not np.allclose(plain.ringdown.s_params, one.ringdown.s_params, rtol=1e-2)
    compare(one.time_series, several.time_series, ulps=True)
    compare(one.s_params, several.s_params)
    compare(one.ringdown.s_params, several.ringdown.s_params)


@pytest.mark.parametrize('path,start', [('graded', 0), ('uniform', 1)])
def test_forward_snapshot_with_ringdown_limits(path, start):
    from rfx import SnapshotSpec

    sim, _, spec, _, _ = scene(path)
    snapshot = SnapshotSpec(interval=4, components=('ez',), start_step=start)
    with pytest.raises(NotImplementedError, match='uniform mesh and SnapshotSpec.start_step=0'):
        evaluate(sim, path, 'forward', 16, host_devices(2), spec=spec, snapshot=snapshot)


def witness_term_peak(jacobians, witness, *, count, checkpoint):
    """Return the larger normalized term at the cell setting the worst bin."""
    main, early = (np.asarray(a, dtype=np.float64).reshape(len(BINS), -1) for a in jacobians)
    difference = np.abs(main - early)
    denominator = np.max(np.abs(main), axis=1)
    assert np.all(denominator > 0)
    index = np.argmax(difference.max(axis=1) / denominator)
    cell = np.argmax(difference[index])
    peak = max(abs(main[index, cell]), abs(early[index, cell]))
    scale = peak / denominator[index]
    print("gradient witness", count, checkpoint, BINS[index], witness.value, peak, denominator[index], scale)
    return scale


def completed_gradients(sim, spec, eps, n, devices, *, checkpoint):
    """Values, both window Jacobians, the uniform forward derivative and the gradient witness."""
    def objectives(e):
        result = sim.forward(n_steps=n, distributed=devices is not None, devices=devices,
            skip_preflight=True, checkpoint=checkpoint, checkpoint_every=37 if checkpoint else None,
            eps_override=e, port_s11_freqs=BINS, ringdown=spec).ringdown
        return jnp.stack([jnp.sum(jnp.abs(s)**2, axis=(0, 1))
                          for s in (result.s_params, result.s_params_long)]), result

    values, pullback, result = jax.vjp(objectives, eps, has_aux=True)
    basis = jnp.eye(values.size, dtype=values.dtype).reshape(-1, *values.shape)
    jacobians = np.asarray(jax.vmap(pullback)(basis)[0]).reshape(*values.shape, *eps.shape)
    del pullback
    _, tangent = jax.jvp(lambda e: objectives(e)[0], (eps,), (jnp.ones_like(eps),))
    witness = gradient_witness(*jacobians, ringdown=result, bin_axis=0)
    assert witness.judged and witness.ok, witness
    scale = witness_term_peak(jacobians, witness, count=len(devices) if devices else 1,
                              checkpoint=checkpoint)
    return np.asarray(values), jacobians, np.asarray(tangent), witness.value, scale


def test_graded_forward_and_reverse_gradients_agree():
    """Forward, reverse and checkpointed derivatives, in the precision that resolves the bar."""
    n = record_length('graded')
    with enable_x64(True):
        sim, grid, spec, _, _ = scene('graded', precision='float64')
        eps = jnp.asarray(fixture_permittivity(sim, grid), jnp.float64)
        plain, checkpointed = (completed_gradients(sim, spec, eps, n, None, checkpoint=checkpoint)
                               for checkpoint in (False, True))
        assert plain[1].dtype == np.float64
    for values, jacobians, tangent, _, _ in (plain, checkpointed):
        for window in range(2):
            compare(jacobians[window].sum(axis=(1, 2, 3)), tangent[window], whole=True)
    compare(plain[0], checkpointed[0])
    for window, bin in np.ndindex(2, len(BINS)):
        compare(plain[1][window, bin], checkpointed[1][window, bin], whole=True)
    assert abs(plain[3] - checkpointed[3]) <= 1e-4 * plain[4]


@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('device_count', [2, 3])
def test_graded_gradients_and_gradient_witness(device_count, checkpoint):
    n = record_length('graded')
    sim, grid, spec, _, _ = scene('graded')
    eps = jnp.asarray(fixture_permittivity(sim, grid), jnp.float32)
    one, several = (completed_gradients(sim, spec, eps, n, devices, checkpoint=checkpoint)
                    for devices in (None, host_devices(device_count)))
    for window in range(2):
        compare(one[0][window], several[0][window])
        compare(one[2][window], several[2][window], whole=True)
        for bin in range(len(BINS)):
            compare(one[1][window, bin], several[1][window, bin], whole=True)
    assert abs(several[3] - one[3]) <= 1e-4 * one[4]
