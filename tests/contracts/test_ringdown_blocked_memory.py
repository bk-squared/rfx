"""Equal pre-run and actual-rank memory admission for ring-down fits."""

import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.measurement import matrix_pencil as pencil
from tests.unit.sparams.test_ringdown_run import _box, FREQS


def test_run_and_forward_refuse_stage2_before_first_step(monkeypatch):
    """A captured lane callable must never execute; both refusals preserve identical detail."""
    monkeypatch.setattr(pencil, '_RESIDUE_BLOCK_TARGET_BYTES', 2**40)
    n_win, nd, channels = 300, 300, 2
    columns = int(.33*nd)
    rows = nd-columns
    capacity = min(rows, columns*channels)
    stage1 = 1.87*16*(3*rows*columns*channels + rows*capacity
                      + 2*capacity*columns*channels + 4*capacity**2)
    width = capacity+channels
    stage2 = 1.71*16*5*(n_win*width + width**2)
    assert stage2 > stage1
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', (stage1+stage2)/2)
    original_run, original_forward = rd.RingdownRun.run, rd.RingdownForward.run
    steps = []

    def forbidden(**kwargs):
        steps.append(kwargs)
        pytest.fail('field lane reached before static stage-2 refusal')

    def wrapped_run(plan, call):
        return original_run(plan, forbidden)

    def wrapped_forward(plan, call):
        return original_forward(plan, forbidden)

    monkeypatch.setattr(rd.RingdownRun, 'run', wrapped_run)
    monkeypatch.setattr(rd.RingdownForward, 'run', wrapped_forward)
    errors = []
    for entry in ('run', 'forward'):
        sim = _box('uniform')
        kwargs = dict(n_steps=600, skip_preflight=True, ringdown=rd.RingdownSpec())
        with pytest.raises(rd.IdentificationMemoryRefused) as caught:
            if entry == 'run':
                sim.run(compute_s_params=True, s_param_freqs=FREQS, **kwargs)
            else:
                sim.forward(port_s11_freqs=FREQS, **kwargs)
        errors.append(caught.value)
    assert not steps, 'no field step may execute'
    assert type(errors[0]) is type(errors[1])
    assert str(errors[0]) == str(errors[1]), 'run and forward refusal messages differ'
    for error in errors:
        assert error.stage == 2 and error.r == capacity
        assert error.needed_bytes == stage2, (error.needed_bytes, stage2)
        assert (error.n_win, error.Nd, error.C) == (n_win, nd, channels)
        assert np.isfinite(error.needed_bytes)


def test_run_and_forward_refuse_retained_qr_at_joint_rank(monkeypatch):
    """Give both public entries the same full-rank record at the identification boundary."""
    import jax
    from tests.unit.sparams.test_ringdown_probe_channels import box, spec

    y = np.random.default_rng(1595).normal(size=(900, 2))
    extract = rd._extract_identification

    def synthetic(series, dt, n_start, n_stop, **kw):
        assert series[n_start:n_stop].shape == y.shape
        return extract(y, dt, 0, len(y), **kw)

    monkeypatch.setattr(rd, '_extract_identification', synthetic)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 24_029_829.12)
    request = spec(freq_max=.1 / float(box()._build_grid().dt), guard=1., sv_rel=1e-12)
    kw = dict(n_steps=1800, skip_preflight=True, ringdown=request)
    with pytest.raises(rd.IdentificationMemoryRefused) as host:
        box().run(**kw)
    exc = host.value
    assert (exc.stage, exc.r, exc.n_win, exc.Nd, exc.C) == (2, 282, 900, 430, 2)
    assert exc.needed_bytes == 1.71*16*5*(430*284 + 284**2)
    assert exc.bound_bytes == 24_029_829.12
    assert str(exc).startswith('joint-pole-capacity: ')
    with pytest.raises(Exception) as traced:
        jax.block_until_ready(box().forward(**kw).ringdown.probe_spectra)
    assert str(exc) in str(traced.value)


@pytest.mark.parametrize('n,rank,block,bound', [
    (600, 184, 300, 12_000_000),
    (900, 282, 430, 24_029_829.12),
    (900, 260, 430, 24_029_829.12),
])
def test_joint_fit_budget_uses_larger_block_at_actual_rank(monkeypatch, n, rank, block, bound):
    """The raw block wins at 600. At 900 the retained QR wins even below capacity."""
    from unittest.mock import patch
    from rfx.measurement import ringdown_joint

    y = np.random.default_rng(1595).normal(size=(n, 2))
    if rank == 260:
        y.fill(0.)
        y[[60, 580], 0] = [1., -1.]
        y[[320, 840], 1] = [1., -1.]
    kw = dict(freq_max=.1, guard=1., sv_rel=1e-12)
    width = rank + 2
    needed = 1.71*16*5*(block*width + width**2)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    with patch.object(ringdown_joint, 'fit_joint_coefficients') as fit:
        with pytest.raises(rd.IdentificationMemoryRefused) as host:
            rd.identify(y, 1., 0, n, **kw)
        with pytest.raises(rd.IdentificationMemoryRefused) as traced:
            rd._identify_completion_poles(y, 1., 0, n, n_record=2*n, **kw)
        fit.assert_not_called()
    for exc in (host.value, traced.value):
        assert (exc.stage, exc.r, exc.needed_bytes, exc.bound_bytes) == (2, rank, needed, bound)
        assert (exc.n_win, exc.Nd, exc.C) == (n, n//2-20, 2)
    assert str(host.value) == str(traced.value)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed)
    model = rd.identify(y, 1., 0, n, **kw)
    poles, _ = rd._identify_completion_poles(y, 1., 0, n, n_record=2*n, **kw)
    assert model.factors == (2,) and len(poles) == rank < rd.TRACED_POLE_BUDGET
    np.testing.assert_array_equal(poles, np.r_[model.s, model.s_growing])


def test_retained_qr_refusal_only_fails_long_witness(monkeypatch):
    """The earlier start exceeds the fit limit while the main record still fits."""
    import jax.numpy as jnp
    from rfx.ringdown import _jax as rj
    from tests._x64_compat import enable_x64

    def identify(window):
        return rd._identify_completion_poles(window, 1., 0, len(window), n_record=1200,
                                             freq_max=.1, guard=1., sv_rel=1e-12)

    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 24_029_829.12)
    with enable_x64():
        y = jnp.asarray(np.random.default_rng(1595).normal(size=(900, 2)))
        main = rj.host_poles(identify, y[300:], 184, 1., [.1])
        long = rj.host_poles(rd._witness_identification(identify), y, 282, 1., [.1])
        assert int(main[2]) == rj.STATUS_OK and int(main[4]) == 184
        assert int(long[2]) == rj.STATUS_FAILED and int(long[4]) == -1
        assert not np.any(long[1])
