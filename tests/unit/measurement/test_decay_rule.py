"""The post-drive decay rule on hand-written boundary energies.

Each sequence lists W at counts 10, 20, 30, ... (interval 10, threshold 0.1
unless stated, two consecutive boundaries). The expected stops, criteria and
Diagnostic values are worked out by hand in the comments (with the floor
constant 1e-12 written here, not read from rfx.measurement.decay); the rule
is fed through the same ``check`` the loops call, and the Diagnostic comes
from the same ``finish`` they call.
"""

import math
import warnings

import pytest

from rfx.measurement.decay import DecayStop, finish_decay


def _run(values, *, n_end=10, min_steps=0, consecutive=2):
    rule, asked = DecayStop(.1, min_steps, 10, consecutive, n_end), []
    for count, value in enumerate(values, 1):
        rule.check(count * 10, lambda value=value, count=count: asked.append(count * 10) or value)
    return rule, asked


def test_no_stop_before_drive_end_however_low():
    """With n_end = 40, ref = 10 from count 40 gives 0.5 < 1 at 50 and 60, so two consecutive boundaries stop at 60."""
    rule, asked = _run([1000, .01, .01, 10, .5, .5], n_end=40)
    assert asked == [10, 20, 30, 40, 50, 60]
    assert rule.wmax == 1000
    assert rule.stop == 60
    assert rule.ref == 10
    assert rule.decay_checks == [(40, 10.0, 10.0), (50, .5, 10.0), (60, .5, 10.0)]


def test_reference_rises_after_drive_end():
    """With the reference frozen at its first value, 5 < 1 would never hold."""
    rule, _ = _run([10, 100, 5, 5])
    assert rule.stop == 40
    assert [row[2] for row in rule.decay_checks] == [10, 100, 100, 100]


def test_one_boundary_dip_recovers():
    """The 20 at counts 30 and 50 resets each one-boundary dip, preventing two in a row."""
    rule, _ = _run([100, 1, 20, 1, 20])
    assert rule.stop is None
    assert rule.below == 0


def test_min_steps_beyond_crossing():
    """Counts before min_steps = 45 cannot stop, so the first stop is 50, the first boundary >= 45."""
    rule, _ = _run([100, 1, 1, 1, 1], min_steps=45)
    assert rule.stop == 50
    assert [row[0] for row in rule.decay_checks] == [50]


def test_drive_never_ended_reads_nothing():
    rule, asked = _run([100, 1, 1, 1, 1], n_end=None)
    assert asked == []
    assert rule.stop is None and rule.decay_checks == []


def test_off_boundary_counts_are_not_read():
    rule = DecayStop(.1, 0, 10, 2, 0)
    rule.check(15, lambda: pytest.fail("W read off a k * interval boundary"))
    assert rule.decay_checks == []


@pytest.mark.parametrize("consecutive", [1, 0, -1])
def test_refuses_fewer_than_two_with_the_energy_criterion(consecutive):
    with pytest.raises(ValueError, match="decay_energy_consecutive must be >= 2"):
        DecayStop(.1, 0, 10, consecutive, 10)
    assert DecayStop(0., 0, 10, consecutive, None, enabled=False).stop is None


FLOOR_TEXT = ("below about 1e-12 of the drive's peak energy the remaining field is at the "
              "single-precision rounding level of the drive's peak field; the requested "
              "threshold was not met")


def _end(values, *, thr, n_end, steps):
    rule = DecayStop(thr, 0, 10, 2, n_end)
    for count, value in enumerate(values, 1):
        if rule.check(count * 10, lambda value=value: value) is not None:
            break
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        diagnostic = finish_decay(rule, steps)
    return diagnostic, [str(w.message) for w in caught]


def test_threshold_end_diagnostic():
    """The threshold 0.1 * 100 = 10 exceeds the floor 1e-12 * 1000, so 5 at 30 and 40 stops on the threshold."""
    d, warned = _end([1000, 100, 5, 5, 5], thr=.1, n_end=20, steps=40)
    assert (d.code, d.severity, d.subject) == ("until_decay.stop", "info", "threshold")
    v = d.values
    assert v["criterion"] == "threshold" and v["quantity"] == "conserved_energy"
    assert (v["requested_threshold"], v["stop_step"], v["drive_end_step"]) == (.1, 40, 20)
    assert v["reached"] == pytest.approx(5 / 100, rel=1e-12)
    assert v["floor_ratio"] == pytest.approx(1e-12 * 1000 / 100, rel=1e-12)
    assert not warned


def test_floor_end_diagnostic_and_one_warning():
    """The 0.5 at counts 40 and 50 has stopped falling below the floor 1e-12 * 1e12 = 1, giving two floor boundaries and a stop at 50."""
    d, warned = _end([1e12, 1, .5, .5, .5], thr=1e-4, n_end=20, steps=50)
    assert (d.severity, d.subject, d.values["criterion"]) == (
        "warning", "float32_floor", "float32_floor")
    assert d.values["stop_step"] == 50
    assert d.values["reached"] == pytest.approx(.5, rel=1e-12)
    assert d.values["floor_ratio"] == pytest.approx(1.0, rel=1e-12)
    msg = d.message
    assert (msg.index("requested threshold 0.0001") < msg.index("stopped falling at 0.5")
            < msg.index("(5e-13 of the drive's peak energy)") < msg.index(FLOOR_TEXT))
    assert warned == [msg]


def test_floor_does_not_stop_a_decay_below_it():
    """W falling 30 % per check below the floor is a decaying field, not rounding."""
    values = [1e12] + [0.7 ** k for k in range(12)]
    rule = DecayStop(1e-9, 0, 10, 2, 20)
    for count, value in enumerate(values, 1):
        rule.check(count * 10, lambda value=value: value)
    assert rule.stop is None


def test_floor_stops_a_flat_level_below_it():
    """W flat at 0.3 under the floor stops at the second flat boundary."""
    values = [1e12, 1, .3, .3, .3]
    rule = DecayStop(1e-9, 0, 10, 2, 20)
    for count, value in enumerate(values, 1):
        rule.check(count * 10, lambda value=value: value)
    assert (rule.stop, rule.criterion) == (50, "float32_floor")


def test_cap_end_diagnostic():
    """W stays at 5 > max(1e-3 * 10, 1e-12 * 1000), so the run reaches its cap."""
    d, warned = _end([1000, 10, 5, 5, 5, 5], thr=1e-3, n_end=20, steps=60)
    assert (d.severity, d.subject, d.values["criterion"]) == ("warning", "cap", "cap")
    assert d.values["stop_step"] == 60
    assert d.values["reached"] == pytest.approx(.5, rel=1e-12)
    assert d.values["floor_ratio"] == pytest.approx(1e-12 * 1000 / 10, rel=1e-12)
    assert not warned


def test_drive_still_on_cap_has_no_level():
    d, _ = _end([1, 1, 1], thr=1e-3, n_end=None, steps=30)
    assert d.values["criterion"] == "cap"
    assert math.isnan(d.values["reached"]) and math.isnan(d.values["drive_end_step"])


@pytest.mark.parametrize("tau_max", [float("inf"), float("-inf"), float("nan"), -100.])
def test_enabled_decay_stop_refuses_unavailable_echo_bound(tau_max):
    """An enabled decay stop requires a finite, non-negative echo delay bound."""
    from types import SimpleNamespace

    from rfx.errors import RfxRefusal
    from rfx.measurement.decay import make_field_decay_stop

    with pytest.raises(RfxRefusal, match="echo delay bound unavailable"):
        make_field_decay_stop(
            SimpleNamespace(dt=1.), materials=object(), thr=.1, min_steps=0,
            interval=10, max_steps=30, n_end=0, echo_bound=dict(tau_max=tau_max))


def test_echo_ready_diagnostic_is_nan_for_a_directly_edited_rule():
    """A caller can still edit a rule to have no finite echo-ready step."""
    from types import SimpleNamespace

    from rfx.measurement.decay import make_field_decay_stop

    rule = make_field_decay_stop(
        SimpleNamespace(dt=1.), materials=object(), thr=.1, min_steps=0,
        interval=10, max_steps=30, n_end=0, echo_bound=dict(tau_max=1.))
    rule.echo_bound = dict(tau_max=float("inf"))
    diagnostic = finish_decay(rule, 30)
    assert diagnostic.values["criterion"] == "cap"
    assert diagnostic.values["stop_step"] == 30
    assert math.isnan(diagnostic.values["echo_ready_step"])


def test_echo_after_cap_reports_first_eligible_check_without_scanning():
    rule = DecayStop(.1, 0, 10, 2, 1, dt=1., echo_bound={"tau_max": 1e12})
    values = finish_decay(rule, 30).values
    assert values["criterion"] == "cap" and values["stop_step"] == 30
    assert values["echo_ready_step"] == 4_100_000_000_000


@pytest.mark.parametrize("tau,end,interval,expected", [(1., 0, 1, 5), (1.5, 0, 1, 8), (1., 8, 3, 12)])
def test_first_echo_check_respects_rounded_half_record(tau, end, interval, expected):
    rule = DecayStop(.1, 0, interval, 2, end, dt=1., echo_bound={"tau_max": tau})
    assert finish_decay(rule, 3).values["echo_ready_step"] == expected


def test_forced_length_has_no_record():
    assert finish_decay(DecayStop(0., 0, 10, 2, 10, enabled=False), 30) is None


def test_continuous_drive_does_not_hide_a_nonfinite_source():
    from types import SimpleNamespace

    import numpy as np

    from rfx.measurement.decay import drive_end

    grid = SimpleNamespace(dt=1e-12)
    active = SimpleNamespace(waveform=np.ones(4))
    pulse = SimpleNamespace(waveform=np.array([1., 0., 0., 0.]))
    bad = SimpleNamespace(waveform=np.array([1., np.nan, 0., 0.]))
    assert drive_end(grid, 4, sources=(active, pulse)) is None
    for index, pair in enumerate(((bad, active), (active, bad))):
        with pytest.raises(ValueError, match=rf"source\[{index}\].*nonfinite"):
            drive_end(grid, 4, sources=pair)


def test_waveguide_port_without_its_applied_table_is_refused():
    """A port initialised without dt holds a (1,) zero sentinel instead of its applied incident table, so its drive end cannot be read."""
    from types import SimpleNamespace

    import jax.numpy as jnp

    from rfx.measurement.decay import drive_end

    grid = SimpleNamespace(dt=1e-12)
    port = SimpleNamespace(src_amp=1.0, e_inc_table=jnp.zeros((1,)))
    with pytest.raises(ValueError, match=r"waveguide port\[0\] was initialised without dt"):
        drive_end(grid, 100, waveguide_ports=(port,))
    table = jnp.concatenate([jnp.ones(30), jnp.zeros(40)])
    assert drive_end(grid, 100, waveguide_ports=(SimpleNamespace(src_amp=1.0, e_inc_table=table),)) == 30
    held = jnp.concatenate([jnp.ones(30), jnp.full(40, .5)])
    active = SimpleNamespace(src_amp=1.0, e_inc_table=held)
    assert drive_end(grid, 100, waveguide_ports=(active,)) is None
    with pytest.raises(ValueError, match=r"waveguide port\[1\] was initialised without dt"):
        drive_end(grid, 100, waveguide_ports=(active, port))


def test_threshold_label_when_the_whole_final_run_is_below_the_threshold():
    """The 1e-14 and 1e-15 at counts 2 and 3 are below the threshold 1e-6 * 1e-7 = 1e-13 itself, so the stop is on the threshold."""
    rule = DecayStop(1e-6, 0, 1, 2, 1)
    for count, w in enumerate([1.0, 1e-7, 1e-14, 1e-15]):
        rule.check(count, lambda w=w: w)
    assert (rule.stop, rule.criterion) == (3, "threshold")


def test_floor_flatness_is_per_50_steps_not_per_check():
    """W falling 2 % per check at interval 10 is 9.6 % per 50 steps, still decaying rather than flat."""
    values = [1e12] + [0.98 ** k for k in range(15)]
    rule = DecayStop(1e-9, 0, 10, 2, 20)
    for count, value in enumerate(values, 1):
        rule.check(count * 10, lambda value=value: value)
    assert rule.stop is None
