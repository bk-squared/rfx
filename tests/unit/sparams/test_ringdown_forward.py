"""``Simulation.forward(..., ringdown=RingdownSpec())``: the completed S inside the differentiable program (issue #1254).

Physics. The 12 x 11 x 5 mm metal box filled with eps_r 2.2 of
``test_ringdown_run.py`` rings in its TM110 mode near 12.4 GHz with a loaded Q
of about 230, an amplitude decay time of 5.9 ns. Scaling the fill's
permittivity by ``p`` moves the resonance as ``p**-1/2``, so the gradient of
``sum_f |S11(f)|^2`` over 8-18 GHz is dominated by the resonance's shift. A
record cut while the box rings has no record of where the resonance moves to:
the plain 2.86 ns (1500-step) record's gradient is -2.2 where the settled
answer is -90.36, and a 7.6 ns record's is +0.27. The completion adds the
unrecorded tail of the port voltage and current in closed form from the poles
of the record's second half, and its derivative carries the shift: the
completed 2.86 ns gradient is 0.16 % from the settled one.

What is pinned here:

* the completed S of ``forward()`` is ``run(ringdown=...)``'s completion of the
  same record, on both lanes: the host identification sees the same float64
  channels (poles and witnesses equal bit for bit), and the traced value,
  computed in float32, is within float32 rounding of the float64 one;
* every other output of ``forward()`` is byte-identical with and without
  ``ringdown=``, and ``ringdown=None`` stages no host callback;
* the report is ``None`` while traced and ``run()``'s report (W0, W1, WE ...)
  plus the traced-vs-float64 witness on a concrete result, also one returned
  by ``jax.jit``; a failed identification gives NaN in value and gradient,
  not an exception;
* inside the traced program the tail-free S of the rebuilt port V and I is
  checked against the run's own S (bar 1e-3 on S): a rebuild that changes S
  is NaN in value and gradient, eager and jitted; a clean 30,000-step record
  across the resonance passes; a common one-step delay of every channel,
  which S cannot see, is left to the host W0;
* ``jax.grad`` through the completion agrees with a central difference of the
  completed value (a consistency check on ONE record length, not the
  record-length witness);
* the completed gradient of a short record is the long record's within 1 %,
  the plain one is not; the gradient witness ``WE_gradient`` (the gradient
  through the [T/4, T] completion against the one through [T/2, T]) reads the
  actual gradient error, and says when it cannot be formed;
* what the completion does not cover is refused.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import GaussianPulse
from rfx.ringdown import _jax as rj
from rfx import ringdown as rd
from rfx.ringdown import RingdownSpec, gradient_witness
from rfx.sources.sources import CWSource
from tests._x64_compat import enable_x64
from tests.unit.sparams.test_ringdown_run import FREQS, MM, N_SHORT, _box, _digest, _run_captured

#: The traced float32 completion against run()'s float64 one, max |S| over
#: every bin and entry: measured 3.0e-6 / 1.7e-6 (uniform, 1500 steps; JAX
#: 0.10.2 / 0.4.33), 1.5e-6 / 1.8e-6 (graded, 2500 steps) and at most 3.0e-6
#: on a three-cell port, where run()'s own complex64 accumulator round-off in
#: Result.s_params is 2.4e-6 (uniform) and 4.7e-6 (graded). Bar: 5x the largest.
BAR_VALUE_F32 = 1.5e-5
#: The same difference per bin in units of the peak incident wave,
#: |S_fwd - S_run| |a| / max|a| with a = V_port + Z0 I: float32 rounding in V
#: and I divided by the incident wave. Measured 6.7e-8 .. 2.4e-7 on the
#: bandwidth-0.42 pulse (a bin driven at 3.6e-4 of the peak). Bar: about 6x.
BAR_VALUE_F32_INCIDENT = 1.5e-6
#: K in the weak-bin bar max(own, K eps32 / a_rel): twice the measured maximum
#: of err a_rel / eps32 (1.416), rounded up; see the test using it
WEAK_BIN_K = 3
#: The same under scoped x64 (the map in complex128), 600-step records:
#: measured 3.8e-8 on the uniform lane (the complex64 rounding of run()'s
#: (1, 1, nf) S container there) and 0.0 on the graded lane. Bar: about 5x.
BAR_VALUE_X64 = 2.0e-7
#: The completed gradient's reference record and the short one.
N_GRAD_SHORT, N_GRAD_LONG = 1500, 4000


def _kw(lane):
    return {"port_s11_freqs": FREQS if lane == "uniform" else
            np.linspace(2e9, 20e9, 50)}


def _run_kw(lane):
    return {"s_param_freqs": FREQS if lane == "uniform" else None}


def _as_run_layout(lane, s):
    s = np.asarray(s)
    return s


# ---------------------------------------------------------------------------
# The value: run()'s completion, and nothing else moves
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _pair(lane):
    """run(ringdown=) and forward(ringdown=) of the short record, and the plain forward()."""
    n = N_SHORT[lane]
    r = _box(lane).run(n_steps=n, compute_s_params=True, skip_preflight=True,
                       ringdown=RingdownSpec(), **_run_kw(lane))
    plain = _box(lane).forward(n_steps=n, skip_preflight=True, **_kw(lane))
    f = _box(lane).forward(n_steps=n, skip_preflight=True, ringdown=RingdownSpec(),
                           **_kw(lane))
    return r, plain, f


@pytest.mark.parametrize("lane", ["uniform", "graded"])
def test_the_completed_value_is_run_s(lane):
    r, _plain, f = _pair(lane)
    S_run = r.ringdown.s_params.astype(np.complex128)
    S_fwd = _as_run_layout(lane, f.ringdown.s_params).astype(np.complex128)
    assert f.ringdown.s_params.shape == np.asarray(f.s_params).shape
    assert f.ringdown.s_params.dtype == np.asarray(f.s_params).dtype
    assert np.array_equal(np.asarray(f.ringdown.freqs), np.asarray(f.freqs))
    d = float(np.max(np.abs(S_fwd - S_run)))
    rep_r, rep_f = r.ringdown.report, f.ringdown.report
    print(f"\n[{lane}, {N_SHORT[lane]} steps] |S_forward - S_run| = {d:.2e}; run()'s "
          f"accumulator round-off {rep_r.s_accumulator_roundoff:.2e}; WE {rep_f.witness('WE').value:.2e}")
    assert d <= BAR_VALUE_F32, d
    # one identification: the host saw the same channels run() saw
    assert rep_f.poles == rep_r.poles
    for name in ("W0", "W1", "WE", "W2"):
        assert rep_f.witness(name).value == rep_r.witness(name).value, name
    assert rep_f.witness("traced").value == pytest.approx(d, rel=1e-12)
    assert rep_f.witness("traced").ok and rep_f.witness("W0").value <= rd.W0_REL_BAR


@pytest.mark.parametrize("lane", ["uniform", "graded"])
def test_a_three_cell_port_completes_its_whole_gap_voltage(lane):
    """A port three cells long: forward()'s traced rebuild must use the
    whole-gap voltage (the sum over the live edges), as run()'s float64 one
    does; a completion fed the midpoint cell's voltage is 0.9 off in |S|."""
    n = 1000
    r = _box(lane, cells=3).run(n_steps=n, compute_s_params=True, skip_preflight=True,
                                ringdown=RingdownSpec(), **_run_kw(lane))
    f = _box(lane, cells=3).forward(n_steps=n, skip_preflight=True,
                                    ringdown=RingdownSpec(), **_kw(lane))
    d = float(np.max(np.abs(_as_run_layout(lane, f.ringdown.s_params).astype(np.complex128)
                            - r.ringdown.s_params.astype(np.complex128))))
    print(f"\n[{lane}, 3-cell port, {n} steps] |S_forward - S_run| = {d:.2e}")
    assert r.ringdown.report.completed
    assert d <= BAR_VALUE_F32, d


def test_the_value_under_x64_is_tighter():
    """Under scoped x64 the map computes in complex128: forward() against
    run() on both lanes, 600-step records."""
    out = {}
    with enable_x64():
        for lane in ("uniform", "graded"):
            r = _box(lane).run(n_steps=600, compute_s_params=True, skip_preflight=True,
                               ringdown=RingdownSpec(), **_run_kw(lane))
            f = _box(lane).forward(n_steps=600, skip_preflight=True,
                                   ringdown=RingdownSpec(), **_kw(lane))
            out[lane] = float(np.max(np.abs(
                _as_run_layout(lane, f.ringdown.s_params).astype(np.complex128)
                - r.ringdown.s_params.astype(np.complex128))))
            assert f.ringdown.report.witness("W0").value <= rd.W0_REL_BAR
    print(f"\n[x64, 600 steps] |S_forward - S_run| {out}")
    assert max(out.values()) <= BAR_VALUE_X64, out


@pytest.mark.parametrize("lane", ["uniform", "graded"])
def test_every_other_output_is_byte_identical(lane):
    _r, plain, f = _pair(lane)
    fields = [x for x in plain._fields if x != "ringdown"]
    a, b = {}, {}
    for x in fields:
        _digest(getattr(plain, x), x, a)
        _digest(getattr(f, x), x, b)
    assert a.keys() == b.keys(), sorted(set(a) ^ set(b))
    differ = [k for k in a if a[k] != b[k]]
    assert not differ, differ
    assert plain.settling_db == f.settling_db
    assert plain.ringdown is None
    assert np.asarray(f.time_series).shape == (N_SHORT[lane], 1)


def test_a_model_without_probes_keeps_its_port_cell_series():
    """forward()'s uniform lane records each port's own cell when the model
    declares no probe; with ``ringdown=`` those columns are unchanged."""
    def build():
        sim = _box("uniform")
        sim._probes.clear()
        return sim

    plain = build().forward(n_steps=600, skip_preflight=True, port_s11_freqs=FREQS)
    f = build().forward(n_steps=600, skip_preflight=True, port_s11_freqs=FREQS,
                        ringdown=RingdownSpec())
    assert np.asarray(plain.time_series).shape == (600, 1)
    assert np.array_equal(np.asarray(plain.time_series), np.asarray(f.time_series))
    assert f.ringdown.report.completed


@pytest.mark.parametrize("lane", ["uniform", "graded"])
def test_ringdown_none_stages_the_same_program(lane):
    """``ringdown=None`` traces to the program ``forward()`` traces without the
    argument; ``ringdown=`` adds its own callback. (Against main 7b2fc25d the jaxpr
    text and every output were compared by hash on this box and the #1229
    patch boards, both lanes: identical.)"""
    sim = _box(lane)
    shape = tuple((sim._build_grid() if lane == "uniform"
                   else sim._build_nonuniform_grid()).shape)

    def f(e, **kw):
        r = sim.forward(n_steps=600, skip_preflight=True, eps_override=e,
                        **_kw(lane), **kw)
        return r.time_series, r.s_params

    e = jnp.full(shape, 2.2, jnp.float32)
    j_none = str(jax.make_jaxpr(lambda x: f(x, ringdown=None))(e))
    j_bare = str(jax.make_jaxpr(f)(e))
    j_ring = str(jax.make_jaxpr(lambda x: f(x, ringdown=RingdownSpec()))(e))
    assert j_none == j_bare
    assert j_ring.count("callback") > j_none.count("callback")


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def test_the_report_is_none_while_traced():
    sim = _box("uniform")
    seen = {}

    def f(p):
        r = sim.forward(n_steps=600, skip_preflight=True, port_s11_freqs=FREQS,
                        eps_override=jnp.full(tuple(sim._build_grid().shape), 2.2,
                                              jnp.float32) * p,
                        ringdown=RingdownSpec())
        seen["report"] = r.ringdown.report
        return r.ringdown.s_params

    jax.jit(f)(jnp.float32(1.0))
    assert seen["report"] is None


#: Bins across TM110 (12.42 GHz), where the port accumulators are largest.
DENSE = np.linspace(12.30e9, 12.55e9, 101)


@pytest.mark.parametrize("lane, bins, n", [pytest.param("uniform", "8-18 GHz", 4000, marks=pytest.mark.slow),
                                           ("graded", "lane", 4000),
                                           ("uniform", "across TM110", 16000)])
def test_a_jitted_long_record_reads_w0_ok(lane, bins, n):
    """The ``ringdown`` output a jitted function returns is concrete, and its
    report is judged as an eager call's. The user's program rounds the port
    accumulators differently with the probe series bit-identical: measured
    (JAX 0.10.2) 26 ULP / 1.9e-6 of the peak at 4,000 steps (uniform), and
    182 ULP / 1.1e-5 at 16,000 steps with the bins across the resonance --
    over the earlier 1e-5 bar, inside W0's 1e-4."""
    sim = _box(lane)
    grid = sim._build_grid() if lane == "uniform" else sim._build_nonuniform_grid()
    eps = jnp.full(tuple(grid.shape), 2.2, jnp.float32)
    kw = (_kw(lane) if lane == "graded" else
          {"port_s11_freqs": DENSE if bins == "across TM110" else FREQS})

    def f(p):
        return sim.forward(n_steps=n, skip_preflight=True, eps_override=eps * p,
                           ringdown=RingdownSpec(), **kw).ringdown

    out = jax.jit(f)(jnp.float32(1.0))
    assert isinstance(out, rd.RingdownForwardResult)
    rep = out.report
    w0 = rep.witness("W0")
    print(f"\n[{lane}, {bins}, jitted, {n} steps] W0 {w0.value:.3g} of the peak; ULPs "
          f"{ {k: round(v, 1) for k, v in rep.w0_ulps.items()} }")
    assert out.report is rep                             # computed once
    assert rep.completed and w0.ok and w0.value <= rd.W0_REL_BAR
    assert rep.witness("W1").ok and rep.witness("traced").ok


# ---------------------------------------------------------------------------
# In-program consistency: a rebuild that is not the port's V and I is NaN
# ---------------------------------------------------------------------------

def _wrong_h_loop(monkeypatch):
    """The Ez port's Ampere-loop legs differenced along the swapped axes."""
    monkeypatch.setitem(rd._LOOP_LEGS, "ez", (("hy", 1), ("hx", 0)))


def _midpoint_voltage(monkeypatch):
    """The traced rebuild takes the midpoint cell's voltage of a 3-cell port."""
    orig = rd._port_vi

    def vi(lane, pm, metrics, e, hx, hy, hz):
        v, v_port, i_val = orig(lane, pm, metrics, e, hx, hy, hz)
        if not isinstance(e, np.ndarray) and getattr(e, "ndim", 0) == 2:
            return v, v, i_val
        return v, v_port, i_val

    monkeypatch.setattr(rd, "_port_vi", vi)
    import rfx.stepping.ringdown_emulation as ringdown_emulation
    monkeypatch.setattr(ringdown_emulation, "_port_vi", vi)


def _half_step_dropped(monkeypatch):
    """The traced S assembly drops the current's half-step phase."""
    import rfx.core.dft_utils as dft_utils
    orig = rd.RingdownForward._traced

    def traced(self, result, channels):
        with monkeypatch.context() as m:
            m.setattr(dft_utils, "half_step_current_phase",
                      lambda f, dt: np.ones(np.shape(f), np.complex64))
            return orig(self, result, channels)

    monkeypatch.setattr(rd.RingdownForward, "_traced", traced)


def _shift(channels, which):
    late = jnp.concatenate([jnp.zeros_like(channels[:1]), channels[:-1]], axis=0)
    return jnp.where(jnp.asarray(which)[None, :], late, channels)


def _current_one_step_late(monkeypatch):
    """The traced rebuild reads the H samples (the current) one step late."""
    orig = rd.RingdownForward._traced

    def traced(self, result, channels):
        h_cols = np.array([comp.startswith("h") for comp, _idx in self.probe_keys])
        return orig(self, result, _shift(channels, h_cols))

    monkeypatch.setattr(rd.RingdownForward, "_traced", traced)


def _every_channel_one_step_late(monkeypatch):
    """Every port channel one step late: V and I delayed together."""
    orig = rd.RingdownForward._traced

    def traced(self, result, channels):
        return orig(self, result, _shift(channels, np.ones(len(self.probe_keys), bool)))

    monkeypatch.setattr(rd.RingdownForward, "_traced", traced)


def _loss_and_grad(sim, n, *, jit, bins=FREQS):
    graded = bool(sim._uses_nonuniform_mesh)
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    eps = jnp.full(tuple(grid.shape), 2.2, jnp.float32)
    kw = {"port_s11_freqs": np.linspace(sim._freq_max / 10, sim._freq_max, 50)
          if graded else bins}

    def loss(p):
        r = sim.forward(n_steps=n, skip_preflight=True, eps_override=eps * p,
                        ringdown=RingdownSpec(), **kw)
        return _loss(r.ringdown.s_params), r.ringdown

    step = jax.value_and_grad(loss, has_aux=True)
    (v, rd_out), g = (jax.jit(step) if jit else step)(jnp.float32(1.0))
    return float(v), float(g), rd_out


@pytest.mark.parametrize("fraction", [0.8, 1.2])
def test_channel_consistency_threshold_on_each_side(fraction, monkeypatch):
    original = rd.RingdownForward._traced
    ratio = fraction * rd.CONSISTENCY_BAR

    def traced(self, result, channels):
        entries = list(result.wire_port_sparams)
        meta, accumulators = entries[0]
        accumulators = list(accumulators)
        accumulators[3] = accumulators[3] / (1.0 - ratio)
        entries[0] = (meta, tuple(accumulators))
        return original(self, result._replace(wire_port_sparams=tuple(entries)), channels)

    monkeypatch.setattr(rd.RingdownForward, "_traced", traced)
    value, grad, result = _loss_and_grad(_box("uniform"), 1500, jit=False)
    assert float(result._consistency) == pytest.approx(ratio, abs=rd.CONSISTENCY_BAR * 0.05)
    if fraction < 1:
        assert np.all(np.asarray(result._status) == rj.STATUS_OK)
        assert np.isfinite(value) and np.isfinite(grad)
    else:
        assert np.all(np.asarray(result._status) == rj.STATUS_INCONSISTENT)
        assert np.isnan(value) and np.isnan(grad)


@pytest.mark.parametrize("jit", [False, True])
def test_missing_h_column_refuses_before_traced_identification(jit, monkeypatch):
    _wrong_h_loop(monkeypatch)
    with pytest.raises(ValueError, match=r'wire port 0.*port:0:mode:0.*hy.*1, 2, 0'):
        _loss_and_grad(_box('uniform'), 1500, jit=jit)


@pytest.mark.parametrize("defect, lane, cells, jit", [
    pytest.param(_midpoint_voltage, "uniform", 3, True, id="_midpoint_voltage-uniform-3-True"),
    pytest.param(_half_step_dropped, "uniform", 1, True, id="_half_step_dropped-uniform-1-True"),
    pytest.param(_half_step_dropped, "graded", 1, True, id="_half_step_dropped-graded-1-True"),
    pytest.param(_current_one_step_late, "uniform", 1, True, id="_current_one_step_late-uniform-1-True"),
    pytest.param(_every_channel_one_step_late, "uniform", 1, False, id="_every_channel_one_step_late-uniform-1-False"),
    pytest.param(_every_channel_one_step_late, "uniform", 1, True, id="_every_channel_one_step_late-uniform-1-True"),
])
def test_a_rebuild_that_is_not_the_port_s_v_and_i_is_nan(defect, lane, cells, jit,
                                                         monkeypatch):
    """Inside the traced program the tail-free DFTs of the rebuilt V_port and I
    are compared with the run's own accumulators, per array relative to its
    peak (W0's quantity; bar 1e-3). A rebuild that is not the port's V and I
    makes the completed value AND its gradient NaN, eager and jitted, where
    before it returned a finite differentiable S that only the host report
    called NOT COMPLETED. That includes every channel one step late, which S
    alone cannot see (V and I share the delay) and run() refuses by W0."""
    defect(monkeypatch)
    v, g, rd_out = _loss_and_grad(_box(lane, cells=cells), 1500, jit=jit)
    c = float(rd_out._consistency)
    print(f"\n[{defect.__name__}, {lane}, jit={jit}] consistency {c:.3g} (bar "
          f"{rd.CONSISTENCY_BAR:g}); loss {v}, gradient {g}")
    assert c > rd.CONSISTENCY_BAR, c
    assert np.isnan(v) and np.isnan(g), (v, g)
    assert np.all(np.asarray(rd_out._status) == rj.STATUS_INCONSISTENT)
    assert np.isnan(rd_out.poles).all()
    assert np.isnan(rd_out.poles_long).all()
    assert np.isnan(rd_out.pole(12.4e9)).all()


def test_a_common_one_step_delay_is_refused_by_w0_too(monkeypatch):
    """Every channel one step late: the host W0 flags it at the accumulator
    level (0.147 of the peak) and the report is NOT COMPLETED, as the in-program
    check made the traced value NaN; the report still carries both of the
    forward-only lines, and the traced one names the check that caused the NaN."""
    _every_channel_one_step_late(monkeypatch)
    f = _box("uniform").forward(n_steps=1500, skip_preflight=True, port_s11_freqs=FREQS,
                                ringdown=RingdownSpec())
    rep = f.ringdown.report
    w0, wt, wc = rep.witness("W0"), rep.witness("traced"), rep.witness("consistency")
    print(f"\n[every channel one step late] W0 {w0.value:.3g}; consistency "
          f"{wc.value:.3g}; traced note: {wt.note}")
    assert not rep.completed and rep.failure.startswith("W0")
    assert w0.value > 100 * rd.W0_REL_BAR
    assert np.all(np.isnan(np.asarray(f.ringdown.s_params)))
    assert wc.judged and not wc.ok and wc.value > rd.CONSISTENCY_BAR
    assert not wt.judged and "in-program consistency check failed" in wt.note
    assert "W0 failed on the host" in wt.note


def _plain_accumulator_floor(captured):
    """Compare the same captured Y in float64 and ordered complex64 arithmetic.

    Accumulate physical E/H stamps, then undo the observable's stamp factors
    so its unchanged measured-column extractor reads those physical totals.
    """
    from rfx.core.dft_utils import port_dft_phase, half_step_current_phase
    Y, dt, freqs, n, _ = captured["args"]
    to_s = captured["kw"]["observable"]
    samples = jnp.asarray(np.asarray(Y)[:n], dtype=jnp.float32)
    bins = np.asarray(freqs)
    zero = jnp.zeros((len(bins), samples.shape[1]), dtype=jnp.complex64)

    def body(total, item):
        step, sample = item
        e = port_dft_phase(step, bins, dt, dtype=jnp.complex64)
        h = port_dft_phase(step, bins, dt, 'H', dtype=jnp.complex64)
        weights = jnp.stack([e if k % 2 == 0 else h
                             for k in range(samples.shape[1])], axis=1)
        return total + sample[None, :] * weights, None

    total, _ = jax.lax.scan(body, zero, (jnp.arange(n, dtype=jnp.int32), samples))
    physical = np.asarray(total).astype(np.complex128)
    stamp = np.exp(-2j * np.pi * bins * float(dt))
    half = np.asarray(half_step_current_phase(bins, dt)).astype(np.complex128)
    base = physical / stamp[:, None]
    base[:, 1::2] /= half[:, None]
    S_direct32 = to_s(base).astype(np.complex128)
    S_plain64 = to_s(captured["kw"]["plain"]).astype(np.complex128)
    return float(np.max(np.abs(S_plain64 - S_direct32))), (physical[:, 0], physical[:, 1])


def test_a_weakly_driven_bin_is_completed_as_run_completes_it():
    """Complete a narrow-pulse record over strong and weak incident bins.

    Status and consistency precede the finite comparison. Strong bins use
    an independent sequential complex64 floor from the same captured Y as
    the float64 observable. Weak bins retain the declared incident-scaled bar.
    """
    pulse = GaussianPulse(f0=13.0e9, bandwidth=0.42, cutoff=4.5)
    r, captured = _run_captured(_box("uniform", pulse=pulse), 3000,
                                ringdown=RingdownSpec())
    f = _box("uniform", pulse=pulse).forward(n_steps=3000, skip_preflight=True,
                                             port_s11_freqs=FREQS, ringdown=RingdownSpec())
    c = float(f.ringdown._consistency)
    S = np.asarray(f.ringdown.s_params)[0, 0].astype(np.complex128)
    assert r.ringdown.report.ok
    assert np.all(np.isfinite(S)) and c <= rd.CONSISTENCY_BAR
    err = np.abs(S - r.ringdown.s_params[0, 0].astype(np.complex128))
    vp, ii = (np.asarray(f.wire_port_sparams[0][1][k]).astype(np.complex128) for k in (3, 1))
    a_rel = np.abs(vp + 50.0 * ii) / np.max(np.abs(vp + 50.0 * ii))
    weighted = float(np.max(err * a_rel))
    O_plain, direct_vi = _plain_accumulator_floor(captured)
    print(f"\n[bandwidth 0.42, 3000 steps] channel consistency {c:.3g}; |S_forward - "
          f"S_run| {err.max():.3g} at {FREQS[err.argmax()] / 1e9:.1f} GHz (|a| "
          f"{a_rel[err.argmax()]:.2e} of its peak); in units of the peak incident wave "
          f"{weighted:.3g}; independent direct-sum floor {O_plain:.3g}")
    assert weighted <= BAR_VALUE_F32_INCIDENT, weighted
    strong = a_rel >= 1.0e-2
    assert strong.any() and (~strong).any()
    direct_v, direct_i = direct_vi
    old_a = np.abs(direct_v + 50.0 * direct_i)
    old_strong = old_a / np.max(old_a) >= 1.0e-2
    print(f"strong masks: direct={old_strong.tolist()} live={strong.tolist()}")
    assert err[strong].max() <= O_plain, (err[strong].max(), O_plain)
    weak_bar = np.maximum(O_plain, WEAK_BIN_K * np.finfo(np.float32).eps / a_rel[~strong])
    assert np.all(err[~strong] <= weak_bar), float(np.max(err[~strong] / weak_bar))


def test_an_x64_run_weights_the_port_dft_in_complex128():
    """Under float64 the port V and I accumulators are complex128 and so are
    their Fourier weights (S2 pre-declaration 7.3): S is the float64 sum of the
    run's own port record at the port's bins, with E at (n+1) dt and H at
    (n+1/2) dt. Until M2 the weights were complex64 on an x64 run too, and the
    weak bins of this pulse carried their rounding: 2.5e-5 of peak before M2,
    5.6e-5 with the one kernel and complex64 weights (3000 steps), 2e-12 now."""
    pulse = GaussianPulse(f0=13.0e9, bandwidth=0.42, cutoff=4.5)
    with enable_x64():
        f = _box("uniform", pulse=pulse, precision="float64").forward(
            n_steps=600, skip_preflight=True, port_s11_freqs=FREQS)
        meta, accs = f.wire_port_sparams[0]
        assert all(np.asarray(accs[k]).dtype == np.complex128 for k in (1, 3))
        record = f.sparam_time_records[0]
        bins = np.asarray(meta.freqs, dtype=np.float64)
        S = np.asarray(f.s_params).ravel()
    n = np.arange(record.samples.shape[0], dtype=np.float64)
    dt = float(f.dt)
    vp = np.exp(-2j * np.pi * bins[:, None] * (n + 1.0) * dt) @ np.asarray(record['V_port'], dtype=np.float64)
    ii = np.exp(-2j * np.pi * bins[:, None] * (n + 0.5) * dt) @ np.asarray(record['I'], dtype=np.float64)
    ref = (vp - 50.0 * ii) / (vp + 50.0 * ii)
    err = float(np.max(np.abs(S - ref)) / np.max(np.abs(ref)))
    print(f"\n[x64, 600 steps] |S - float64 sum of the record| {err:.3g} of peak")
    assert err <= 1.0e-9, err


def _stub_identification(monkeypatch):
    """Poles and tail stubbed out: the check reads only the tail-free S."""
    def poles(identify_window, window, k_max, dt, freqs):
        _, cdt = rj.working_dtypes()
        return (jnp.full(4, np.log(rj.INERT_LAMBDA) / dt, cdt), jnp.zeros(4, jnp.int32),
                jnp.int32(rj.STATUS_OK),
                jnp.full((np.size(freqs), 4), np.log(rj.INERT_LAMBDA), cdt), jnp.int32(0))

    monkeypatch.setattr(rj, "host_poles", poles)
    monkeypatch.setattr(rj, "completion",
                        lambda y, dt, freqs, n0, s0, mask, tail_arg, plain=None, **k:
                        (plain, {"s": s0}) if k.get("return_aux") else plain)


@pytest.mark.parametrize("jit", [pytest.param(False, marks=pytest.mark.slow), True])
def test_a_clean_30000_step_record_across_the_resonance_passes_the_check(jit, monkeypatch):
    """The largest clean reading measured: 30,000 steps (57 ns), bins across
    TM110, where the accumulators' own rounding is largest (7.1e-5, 14x under
    the bar). The identification and tail are stubbed (the check does not read
    them; a real 30,000-step completion takes minutes here); the traced S and
    its gradient stay finite and the status is ok."""
    _stub_identification(monkeypatch)
    v, g, rd_out = _loss_and_grad(_box("uniform"), 30000, jit=jit, bins=DENSE)
    c = float(rd_out._consistency)
    print(f"\n[clean, 30000 steps, across TM110, jit={jit}] consistency {c:.3g} "
          f"(bar {rd.CONSISTENCY_BAR:g})")
    assert np.isfinite(v) and np.isfinite(g), (v, g)
    assert np.all(np.asarray(rd_out._status) == rj.STATUS_OK)
    assert c <= rd.CONSISTENCY_BAR, c


def test_the_report_of_a_batched_result_says_to_take_one_element():
    sim = _box("uniform")
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)

    def f(p):
        return sim.forward(n_steps=600, skip_preflight=True, port_s11_freqs=FREQS,
                           eps_override=eps * p, ringdown=RingdownSpec()).ringdown

    out = jax.vmap(f)(jnp.asarray([1.0, 1.001], jnp.float32))
    assert np.shape(out.s_params) == (2, 1, 1, FREQS.size)
    with pytest.raises(ValueError, match="batched.*tree_map"):
        out.report
    one = jax.tree_util.tree_map(lambda a: a[1], out)
    assert one.report.completed and one.report.witness("W0").ok


def test_a_failed_identification_gives_nan_not_an_exception(monkeypatch):
    def _no_pencil(*_a, **_k):
        raise ValueError("a window of 3 decimated samples is too short for a "
                         "matrix pencil")

    monkeypatch.setattr(rd, "_pencil", _no_pencil)
    f = _box("uniform").forward(n_steps=600, skip_preflight=True,
                                port_s11_freqs=FREQS, ringdown=RingdownSpec())
    assert np.all(np.isnan(np.asarray(f.ringdown.s_params)))
    assert np.all(np.isnan(np.asarray(f.ringdown.s_params_long)))
    assert np.all(np.isfinite(np.asarray(f.s_params)))
    rep = f.ringdown.report
    assert not rep.completed and rep.failure.startswith("identification")


def _no_pencil(*_a, **_k):
    raise ValueError("a window of 3 decimated samples is too short for a matrix pencil")


def _long_window_fails(monkeypatch):
    """The identification on [T/4, T] raises; the one on [T/2, T] runs."""
    orig = rd.identify

    def ident(series, dt, n_start, n_stop, **kw):
        if int(n_stop) - int(n_start) > 0.6 * N_GRAD_SHORT:
            raise ValueError("a window of 3 decimated samples is too short")
        return orig(series, dt, n_start, n_stop, **kw)

    monkeypatch.setattr(rd, "identify", ident)


def _value_and_grads(sim, n, *, jit=True):
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)

    def losses(p):
        r = sim.forward(n_steps=n, skip_preflight=True, port_s11_freqs=FREQS,
                        eps_override=eps * p, ringdown=RingdownSpec())
        return jnp.stack([_loss(r.ringdown.s_params),
                          _loss(r.ringdown.s_params_long)]), r.ringdown

    f = jax.jacrev(losses, has_aux=True)
    jac, rd_out = (jax.jit(f) if jit else f)(jnp.float32(1.0))
    return np.asarray(jac), rd_out


@pytest.mark.parametrize("jit", [False, True])
def test_a_failed_identification_makes_the_gradient_nan(jit, monkeypatch):
    """A failed completion reaches the gradient too: NaN, not 0.0 (a jitted
    value_and_grad used to return (nan, 0.0), an optimiser step on nothing)."""
    monkeypatch.setattr(rd, "_pencil", _no_pencil)
    sim = _box("uniform")
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)

    def loss(p):
        r = sim.forward(n_steps=600, skip_preflight=True, port_s11_freqs=FREQS,
                        eps_override=eps * p, ringdown=RingdownSpec())
        return _loss(r.ringdown.s_params)

    step = jax.value_and_grad(loss)
    v, g = (jax.jit(step) if jit else step)(jnp.float32(1.0))
    assert np.isnan(float(v)) and np.isnan(float(g)), (float(v), float(g))


def test_the_gradient_witness_is_not_formed_when_both_completions_failed(monkeypatch):
    monkeypatch.setattr(rd, "_pencil", _no_pencil)
    jac, rd_out = _value_and_grads(_box("uniform"), N_GRAD_SHORT)
    assert np.all(np.isnan(jac))
    w = gradient_witness(float(jac[0]), float(jac[1]), ringdown=rd_out)
    print(f"\n[both failed] {w.note}")
    assert not w.judged and not w.ok and math.isnan(w.value)
    assert w.note.startswith("not formed") and "against='longer_record'" in w.note
    assert "[window_start T, T]" in w.note and "[window_start/2 T, T]" in w.note


def test_the_gradient_witness_is_not_formed_when_the_long_completion_failed(monkeypatch):
    """Only [T/4, T] fails. The witness says which window and the fallback.
    An objective on ``s_params`` alone keeps a finite gradient (the long window
    is not in its program). The two-cotangent pattern of the witness (jacrev,
    or vjp with (1, 0) and (0, 1)) reads NaN in both gradients: the failed
    window's multiplier is NaN, and its zero cotangent times NaN reaches the
    channels both windows share -- loud, as the witness is not formed anyway."""
    _long_window_fails(monkeypatch)
    jac, rd_out = _value_and_grads(_box("uniform"), N_GRAD_SHORT)
    assert np.all(np.isnan(jac))
    sim = _box("uniform")
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)
    g_main = float(jax.jit(jax.grad(lambda p: _loss(sim.forward(
        n_steps=N_GRAD_SHORT, skip_preflight=True, port_s11_freqs=FREQS,
        eps_override=eps * p, ringdown=RingdownSpec()).ringdown.s_params)))(jnp.float32(1.0)))
    assert np.isfinite(g_main), g_main
    w = gradient_witness(float(jac[0]), float(jac[1]), ringdown=rd_out)
    print(f"\n[long window failed] {w.note}")
    assert not w.judged and not w.ok and math.isnan(w.value)
    assert "[window_start/2 T, T]: the host identification failed" in w.note
    assert "[window_start T, T]:" not in w.note and "against='longer_record'" in w.note


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

def _case_distributed():
    return _box("graded"), {"distributed": True}, "distributed=True"


def _case_no_time_series():
    return _box("graded"), {"emit_time_series": False}, "emit_time_series=False"


def _case_uniform_without_bins():
    return _box("uniform"), {"port_s11_freqs": None}, "needs port_s11_freqs"


def _case_graded_without_bins():
    # forward() computes port S only on request on both meshes (#1373), so the
    # graded completion has no bins of its own either.
    return _box("graded"), {"port_s11_freqs": None}, "needs port_s11_freqs"


def _case_uniform_two_ports():
    return _box("uniform", second_port=True), {}, "supports one wire port"


def _case_lumped():
    sim = _box("uniform")
    sim._ports.clear()
    sim.add_port(position=(4 * MM, 4 * MM, 2 * MM), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=13e9, bandwidth=0.8))
    return sim, {}, r"forward\(ringdown=...\) completes wire-port S-parameters only"


def _case_source_on():
    sim = _box("uniform", pulse=CWSource(f0=10e9))
    return sim, {}, r"forward\(ringdown=...\): the wire port .* is still on"


def _case_stencil_order_4():
    return (_box("uniform", stencil_order=4), {},
            r"forward\(ringdown=...\) is not supported with stencil_order=4.*grid's dt")


def _case_not_a_spec():
    return _box("uniform"), {"ringdown": {"window_start": 0.5}}, "RingdownSpec"


@pytest.mark.parametrize("case", [_case_distributed, _case_no_time_series,
                                  _case_uniform_without_bins, _case_graded_without_bins,
                                  _case_uniform_two_ports,
                                  _case_lumped, _case_source_on, _case_stencil_order_4,
                                  _case_not_a_spec])
def test_what_the_completion_does_not_cover_is_refused(case):
    sim, kw, match = case()
    kw.setdefault("port_s11_freqs", FREQS)
    spec = kw.pop("ringdown", RingdownSpec())
    with pytest.raises((NotImplementedError, ValueError, TypeError), match=match):
        sim.forward(n_steps=400, skip_preflight=True, ringdown=spec, **kw)


def test_a_run_that_stepped_at_another_dt_is_not_completed(monkeypatch):
    """With the stencil refusal removed, the (2,4) box steps at 0.857 of the
    grid's dt while the completion would work in the grid's: the realized
    step is checked, the completed S is NaN (not a number built on the wrong
    dt, which a jitted objective would differentiate unseen), and the report
    names the two steps."""
    monkeypatch.setattr(rd, "_refuse_stencil_order", lambda sim, caller: None)
    f = _box("uniform", stencil_order=4).forward(
        n_steps=1500, skip_preflight=True, port_s11_freqs=FREQS, ringdown=RingdownSpec())
    assert float(f.dt) != float(f.grid.dt)
    assert np.all(np.isnan(np.asarray(f.ringdown.s_params)))
    assert np.all(np.isnan(np.asarray(f.ringdown.s_params_long)))
    rep = f.ringdown.report
    print(f"\n[stencil_order=4, refusal removed] {rep.failure}")
    assert not rep.completed and rep.failure.startswith("solver_dt")
    assert rep.witness("solver_dt").value == pytest.approx(float(f.dt) / float(f.grid.dt))
    # and its gradient is NaN, not 0.0
    sim = _box("uniform", stencil_order=4)
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)
    g = jax.jit(jax.grad(lambda p: _loss(sim.forward(
        n_steps=1500, skip_preflight=True, port_s11_freqs=FREQS, eps_override=eps * p,
        ringdown=RingdownSpec()).ringdown.s_params)))(jnp.float32(1.0))
    assert np.isnan(float(g)), float(g)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------

def _loss(S):
    return jnp.sum(jnp.abs(S) ** 2)


@pytest.mark.slow
def test_plain_and_jitted_gradients_agree_on_a_witness_passing_record():
    """On a record both witnesses pass, jax.grad and jax.jit(jax.grad) agree (#2485).
    Witnesses come first: at 800 steps report.ok holds while the gradient witness fails.
    """
    n = 1000
    sim = _box("uniform")
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)

    def forward(p):
        return sim.forward(n_steps=n, skip_preflight=True, port_s11_freqs=FREQS,
                           eps_override=eps * p, ringdown=RingdownSpec()).ringdown

    def obj(p):
        return _loss(forward(p).s_params)

    def both(p):
        out = forward(p)
        return (_loss(out.s_params), _loss(out.s_params_long)), out

    (_l, _l_long), pullback, rd_out = jax.vjp(both, 1.0, has_aux=True)
    report = rd_out.report
    assert report.ok is True, (
        f"ringdown report: failure={report.failure}; "
        + "; ".join(f"{w.name}: value={w.value}, rule={w.rule}, note={w.note}"
                    for w in report.witnesses if w.judged and not w.ok))

    (g,) = pullback((1.0, 0.0))
    (g_long,) = pullback((0.0, 1.0))
    w = gradient_witness(g, g_long, ringdown=rd_out)
    assert w.judged and w.value <= 1e-2, (
        f"{w.name}: judged={w.judged}, value={w.value}, note={w.note}")

    g_plain = float(jax.grad(obj)(1.0))
    g_jit = float(jax.jit(jax.grad(obj))(1.0))
    assert abs(g_plain - g_jit) <= 1e-4 * max(abs(g_plain), abs(g_jit)), (
        f"g_plain={g_plain}, g_jit={g_jit}, gap={abs(g_plain - g_jit)}")


@functools.lru_cache(maxsize=None)
def _grads(n):
    """d/dp of sum |S11|^2 at p = 1 (the fill's permittivity scaled by p),
    through the main completion, the early-start completion and the plain
    record, from one forward pass; and the call's ``ringdown`` output."""
    sim = _box("uniform")
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)

    def losses(p):
        r = sim.forward(n_steps=n, skip_preflight=True, port_s11_freqs=FREQS,
                        eps_override=eps * p, ringdown=RingdownSpec())
        return jnp.stack([_loss(r.ringdown.s_params), _loss(r.ringdown.s_params_long),
                          _loss(r.s_params)]), r.ringdown

    jac, rd_out = jax.jit(jax.jacrev(losses, has_aux=True))(jnp.float32(1.0))
    g_main, g_long, g_plain = (float(x) for x in np.asarray(jac))
    return g_main, g_long, g_plain, rd_out


def test_a_short_record_completed_gradient_is_the_long_one():
    """The 2.86 ns record's completed gradient is within 1 % of the 7.6 ns
    record's completed gradient; its plain gradient is not within 50 %."""
    g_s, _gl, g_p, _r = _grads(N_GRAD_SHORT)
    g_ref, _gl2, g_ref_plain, _r2 = _grads(N_GRAD_LONG)
    err_c = abs(g_s - g_ref) / abs(g_ref)
    err_p = abs(g_p - g_ref) / abs(g_ref)
    print(f"\n[gradient of sum|S11|^2 in the fill permittivity scale] completed "
          f"{N_GRAD_LONG}-step {g_ref:.5f} (plain {g_ref_plain:.5f}); {N_GRAD_SHORT}-step "
          f"completed {g_s:.5f} ({err_c:.2e} off), plain {g_p:.5f} ({err_p:.2e} off)")
    assert err_c < 1.0e-2, err_c
    assert err_p > 0.5, err_p


def test_the_gradient_witness_reads_the_actual_gradient_error():
    """WE on the gradient against the actual error of the completed gradient
    (the completed 4000-step one as reference): at 600 and 800 steps, where the
    completed gradient is 9 % and 5 % off, it reads within 2x and fails its
    1e-2 bar; at 1500 steps (0.16 % off) it passes."""
    g_ref = _grads(N_GRAD_LONG)[0]
    rows = []
    for n in (600, 800, N_GRAD_SHORT):
        g, g_long, _gp, rd_out = _grads(n)
        w = gradient_witness(g, g_long, ringdown=rd_out)
        actual = abs(g - g_ref) / abs(g_ref)
        rows.append((n, w, actual))
        print(f"\n[{n} steps] WE_gradient {w.value:.3e} ({'ok' if w.ok else 'FAILED'}), "
              f"actual {actual:.3e}, ratio {w.value / actual:.2f}")
    for n, w, actual in rows[:2]:
        assert w.judged and not w.ok, (n, w)
        assert 0.5 < w.value / actual < 2.0, (n, w.value, actual)
    n, w, actual = rows[2]
    assert w.judged and w.ok and actual < w.bar, (n, w, actual)


def test_the_gradient_witness_says_when_it_is_not_formed():
    """The pulse delayed to peak at 0.71 ns is off over [T/2, T] of a 1500-step
    record but at its peak at T/4: WE cannot be formed, and the witness says
    so -- not judged, NaN, pointing at the record 1.5-2x longer."""
    pulse = GaussianPulse(f0=13.0e9, bandwidth=0.8, cutoff=24.0)
    f = _box("uniform", pulse=pulse).forward(
        n_steps=1500, skip_preflight=True, port_s11_freqs=FREQS, ringdown=RingdownSpec())
    w = gradient_witness(1.0, 1.0, ringdown=f.ringdown)
    assert not w.judged and not w.ok and math.isnan(w.value)
    assert w.note.startswith("not formed") and "against='longer_record'" in w.note
    w2 = gradient_witness(1.0, 1.001, against="longer_record")
    assert w2.judged and w2.ok and w2.name == "record_length_gradient"


def test_the_gradient_witness_reads_every_leaf_and_fails_on_nan():
    g = {"a": np.array([1.0, -4.0]), "b": np.array([[0.5]])}
    other = {"a": np.array([1.0, -4.0]), "b": np.array([[0.46]])}
    f = _box("uniform").forward(n_steps=600, skip_preflight=True, port_s11_freqs=FREQS,
                                ringdown=RingdownSpec())
    w = gradient_witness(g, other, ringdown=f.ringdown)
    assert w.value == pytest.approx(0.04 / 0.5) and not w.ok
    bad = {"a": np.array([1.0, np.nan]), "b": np.array([[0.5]])}
    w = gradient_witness(g, bad, ringdown=f.ringdown)
    assert math.isnan(w.value) and not w.ok
    with pytest.raises(TypeError, match="needs ringdown="):
        gradient_witness(g, other)
    with pytest.raises(ValueError, match="different structures"):
        gradient_witness(g, {"a": g["a"]}, ringdown=f.ringdown)


def test_the_gradient_is_the_derivative_of_the_completed_value():
    """``jax.grad`` through the completion against a central difference of the
    completed forward value, both from the SAME 1000-step record (float64
    fields under scoped x64; Richardson-extrapolated steps 2.5e-5 and 5e-5).
    A consistency check of the derivative, not the record-length witness:
    the derivative is the frozen Gauss-Newton one, the value the pencil's, and
    the two agree to the fit's residual. Measured 1.1e-4 at 1000 steps, 7e-6
    at 3000 and 1.2e-3 at 1500."""
    with enable_x64():
        sim = _box("uniform", precision="float64")
        eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float64)

        def loss(p):
            r = sim.forward(n_steps=1000, skip_preflight=True, port_s11_freqs=FREQS,
                            eps_override=eps * p, ringdown=RingdownSpec())
            return _loss(r.ringdown.s_params)

        p = jnp.float64(1.0)
        g = float(jax.jit(jax.grad(loss))(p))
        f = jax.jit(loss)
        fd = {h: (float(f(p + h)) - float(f(p - h))) / (2.0 * h) for h in (2.5e-5, 5e-5)}
    fd0 = fd[2.5e-5] - (fd[5e-5] - fd[2.5e-5]) / 3.0
    rel = abs(g - fd0) / abs(fd0)
    print(f"\n[1000 steps, float64] AD {g:.8f}, central differences {fd}, extrapolated "
          f"{fd0:.8f}: {rel:.2e}")
    assert rel < 1.0e-3, rel


def test_forward_caps_the_pole_count_for_both_long_windows(monkeypatch):
    """A 140,000-step one-port record never traces more than the pole budget."""
    # Shape-only tracing allocates no pencil; test the pole cap independently.
    monkeypatch.setattr(rd, "IDENTIFY_MEMORY_BOUND_BYTES", math.inf)
    sim = _box("graded")
    eps = jnp.full(tuple(sim._build_nonuniform_grid().shape), 2.2, jnp.float32)
    seen = []
    host_poles = rj.host_poles

    def capture(identify_window, window, k_max, dt, freqs):
        seen.append((window.shape[0], k_max))
        return host_poles(identify_window, window, k_max, dt, freqs)

    monkeypatch.setattr(rj, "host_poles", capture)
    jax.eval_shape(lambda p: sim.forward(
        n_steps=140000, skip_preflight=True, eps_override=eps * p,
        ringdown=RingdownSpec(), **_kw("graded")).ringdown, jnp.float32(1.0))
    assert [m for m, _k in seen] == [70000, 105000]
    assert all(0 < k <= rd.TRACED_POLE_BUDGET for _m, k in seen), seen


@pytest.mark.parametrize("lane,n", [("graded", 2500), pytest.param("uniform", 12000, marks=pytest.mark.slow)])
def test_capped_padding_preserves_completed_s(lane, n, monkeypatch):
    """Both completed S arrays agree with the old algebraic padding bound."""
    sim = _box(lane)
    grid = sim._build_grid() if lane == "uniform" else sim._build_nonuniform_grid()
    eps = jnp.full(tuple(grid.shape), 2.2, jnp.float32)
    outputs = []
    budgets = []
    for budget in (rd.TRACED_POLE_BUDGET, 1000000):
        with monkeypatch.context() as m:
            m.setattr(rd, "TRACED_POLE_BUDGET", budget)

            def f(p):
                return sim.forward(n_steps=n, skip_preflight=True, eps_override=eps * p,
                                   ringdown=RingdownSpec(), **_kw(lane)).ringdown

            out = jax.block_until_ready(jax.jit(f)(jnp.float32(1.0)))
            assert np.all(np.asarray(out._status) == rj.STATUS_OK)
            outputs.append((np.asarray(out.s_params), np.asarray(out.s_params_long)))
            budgets.append(np.asarray(out._pole_budgets))
    assert np.any(budgets[0] < budgets[1]), budgets
    for window, (capped, old) in enumerate(zip(*outputs)):
        error = float(np.max(np.abs(capped - old)) / np.max(np.abs(old)))
        print(f"\n[capped S, {lane}, window {window}] K {budgets[0][window]}/"
              f"{budgets[1][window]}, relative error {error:.9e}")
        assert error <= 1e-4, (lane, window, error)


def test_over_budget_reports_the_kept_count_and_each_window_budget(monkeypatch):
    """Callback counts survive JIT and the empty mask on a budget rejection."""
    host_poles = rj.host_poles
    kept = rd.TRACED_POLE_BUDGET + 1

    def over_budget(identify_window, window, k_max, dt, freqs):
        return host_poles(lambda _w: np.full(kept, -1e8 + 1j),
                          window, k_max, dt, freqs)

    monkeypatch.setattr(rj, "host_poles", over_budget)
    sim = _box("graded")
    out = jax.jit(lambda: sim.forward(
        n_steps=2500, skip_preflight=True, ringdown=RingdownSpec(),
        **_kw("graded")).ringdown)()
    assert np.all(np.asarray(out._status) == rj.STATUS_OVER_BUDGET)
    assert np.asarray(out._pole_counts).tolist() == [kept, kept]
    assert int(out._pole_budgets[0]) == rd.TRACED_POLE_BUDGET
    assert np.all(np.isnan(np.asarray(out.s_params)))
    assert np.all(np.isnan(np.asarray(out.s_params_long)))
    report_note = out.report.witness("traced").note
    gradient_note = gradient_witness(1.0, 1.0, ringdown=out).note
    for budget in np.asarray(out._pole_budgets):
        reason = f"kept {kept} poles, more than the {budget} slots the traced completion reserves"
        assert reason in report_note
        assert reason in gradient_note
