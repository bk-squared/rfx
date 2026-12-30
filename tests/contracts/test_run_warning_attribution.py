"""Solve warnings name this caller despite runner, decorator and JAX frames."""
import functools
import inspect
import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._warning_origin import user_stacklevel
from rfx.errors import AccuracyWarning
from rfx.measurement.decay import DCNotEvaluated, DecayStop


def _sim(*, boundary="cpml", waveform=None, amplitude_kind="current", **kwargs):
    sim = Simulation(freq_max=10e9, domain=(.006, .006, .006), dx=.001,
                     boundary=boundary, cpml_layers=2, **kwargs)
    sim.add_source((.003, .003, .003), "ez", amplitude_kind=amplitude_kind, waveform=waveform)
    return sim


def _assert_origin(caught, text):
    hits = [w for w in caught if text in str(w.message)]
    assert hits, [str(w.message) for w in caught]
    assert all(w.filename == __file__ for w in hits), [
        (w.filename, w.lineno, str(w.message)) for w in hits]


def test_stacklevel_counts_from_warn_caller():
    """A function outside rfx uses level 1 to name the warn line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        warnings.warn("caller is level one", stacklevel=user_stacklevel())
    warning, = caught
    assert warning.filename == __file__
    assert warning.lineno == line


@pytest.mark.parametrize("filename", [os.path.join("myjax", "user_mod.py"), "<ipython-input-1-abc>"])
def test_user_frame_is_judged_by_module_not_path(filename):

    code = compile("warnings.warn('user code', stacklevel=user_stacklevel())\n", filename, "exec")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(code, {"__name__": "__main__", "warnings": warnings, "user_stacklevel": user_stacklevel})
    warning, = caught
    assert (warning.filename, warning.lineno) == (filename, 1)

@pytest.mark.parametrize("case,text", [
    ("min-steps", "zero energy checks"),
    ("threshold", "still rising"),
    ("report-every", "goes on without progress lines"),
    ("dc-truncated", "truncation-dominated"),
    ("dc-intrinsic", "it deposits a static charge"),
    ("float32-floor", "single-precision rounding level"),
    ("remnant-no-dc", "No soft drive has relative DC"),
    ("remnant-dc", "a static charge left by a soft drive"),
])
def test_run_warning_origin(monkeypatch, case, text):
    """Each original fixed-count site is emitted by a real plain run().

    DC census, the floor rule and the curl of E are deterministic inputs to their
    emitters; the warning functions and the run/runner/loop call chain stay intact.
    A one-step cap leaves E from injection and H=0 for both remnant branches. That
    field has curl, so the branches get the curl of a static one, which is none.
    """
    PREPARED_OUTCOME_CHECK_INTERVAL = 1000
    sim = (_sim(boundary="pec", amplitude_kind="field") if case == "report-every"
           else _sim(waveform=jnp.ones_like))
    kwargs = dict(n_steps=1, compute_s_params=False, skip_preflight=True)
    if case == "report-every":
        sim.add_refinement(z_range=(0., .004), ratio=2, validation="research")
        kwargs["report_every"] = 1
    else:
        kwargs.update(until_decay=.001, decay_min_steps=0,
                      decay_max_steps=1, decay_check_interval=1)
    rows = []
    if case == "min-steps":
        kwargs["decay_min_steps"] = 2
    elif case == "threshold":
        kwargs["until_decay"] = 2.
    elif case in {"dc-truncated", "dc-intrinsic", "remnant-dc"}:
        rows = [("source[0]", "test pulse", .1, .01,
                 1. if case == "dc-truncated" else None)]
    elif case == "float32-floor":
        rule = DecayStop(1e-4, 0, 10, 2, 20)
        for count, value in enumerate((1e12, 1., .5, .5, .5), 1):
            rule.check(count * 10, lambda: value)
        assert rule.criterion == "float32_floor"
        rule.interval = PREPARED_OUTCOME_CHECK_INTERVAL
        monkeypatch.setattr("rfx.stepping.uniform_loop.make_decay_stop",
                            lambda *a, **k: (rule, lambda *a: 0.))
    if case.startswith("remnant"):
        monkeypatch.setattr("rfx.measurement.decay._curl_share", lambda *a, **k: 0.)
    monkeypatch.setattr("rfx.measurement.decay.dc_census", lambda *a, **k: rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.run(**kwargs)
    _assert_origin(caught, text)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_failed_dc_check_names_each_run_site(monkeypatch, graded):
    profile = np.array([.0009, .0011, .001] * 2) if graded else None
    sim = _sim(waveform=jnp.ones_like, dz_profile=profile)
    row = DCNotEvaluated("source[0]", "test pulse", "RuntimeError: waveform failed")
    monkeypatch.setattr("rfx.measurement.decay.dc_census", lambda *a, **k: [row])
    kwargs = dict(n_steps=1, compute_s_params=False, skip_preflight=True, until_decay=.001,
                  decay_min_steps=0, decay_max_steps=1, decay_check_interval=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        first = inspect.currentframe().f_lineno + 1
        sim.run(**kwargs)
        second = inspect.currentframe().f_lineno + 1
        sim.run(**kwargs)
    failed = [w for w in caught if str(w.message).startswith("soft source at source[0]:")]
    assert [(w.filename, w.lineno) for w in failed] == [(__file__, first), (__file__, second)]
    assert all(w.category is AccuracyWarning and row.error in str(w.message) for w in failed)


@pytest.mark.parametrize("entry", ["run", "forward", "jit-lambda", "jit-partial"])
def test_preflight_warning_origin(entry):
    """In the jit-partial bound-method case, the advisory is emitted while tracing, before the Grid output refusal."""
    sim = Simulation(domain=(.02, .02, .02), dx=.001, freq_max=10e9,
                     boundary="pec", snap="declared")
    sim.add_source((.002, .002, .002), "ez", amplitude_kind="current")
    sim.add_thin_conductor(Box((.004, .004, .006), (.014, .014, .006)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if entry == "jit-lambda":
            jax.jit(lambda: sim.run(n_steps=1, compute_s_params=False).time_series)()
        elif entry == "jit-partial":


            with pytest.raises(TypeError, match="not a valid JAX type"):
                jax.jit(functools.partial(sim.run, n_steps=1, compute_s_params=False))()
        else:
            getattr(sim, entry)(n_steps=1)
    _assert_origin(caught, "preflight found")


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_nonfinite_result_warning_origin(monkeypatch, entry):

    monkeypatch.setattr("rfx.api._spec._nonfinite_fields", lambda result: [("time_series", 1)])
    sim = _sim()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(sim, entry)(n_steps=1, skip_preflight=True)
    _assert_origin(caught, "result contains non-finite values")


@pytest.mark.parametrize("with_probe", [False, True])
def test_zero_energy_warning_origin(with_probe):
    sim = _sim(waveform=jnp.zeros_like)
    if with_probe:
        sim.add_probe((.002, .002, .002), "ez")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.run(n_steps=1, compute_s_params=False, skip_preflight=True)
    _assert_origin(caught, "no field energy was recorded")
