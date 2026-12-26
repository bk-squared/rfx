"""The decay envelope uses the signed flux of the physical box."""

from itertools import product
from types import SimpleNamespace

import jax
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxRefusal
from rfx.measurement.decay import FluxStop, finish_decay
from rfx.measurement.radiated_flux import make_power_ahead, make_radiated_power


def _reader(widths, low, high, *, two_d=False, dtype=np.float32):
    shape = tuple(map(len, widths))
    grid = SimpleNamespace(shape=shape, is_2d=two_d,
                           cells=lambda a: np.asarray(widths["xyz".index(a)]) * 1e-3,
                           interval_to_indices=lambda lo, hi: (lo, hi))
    state = SimpleNamespace(**{f: np.zeros(shape, dtype)
                               for f in ("ex", "ey", "ez", "hx", "hy", "hz")})
    return make_radiated_power(grid, (low, high)), state


def test_local_areas_and_outward_signs():
    read, s = _reader(([9, 2, 1, 9], [5, 1, 3, 9], [7, 4, 2, 9]),
                      (1, 1, 1), (3, 3, 3))
    s.ey[3, 1, 1] = s.hz[3, 1, 1] = 1
    reference = read(s)
    assert reference > 0
    s.ey[3, 1, 1] = 0
    s.ey[3, 2, 2] = s.hz[3, 2, 2] = 1
    assert read(s) / reference == pytest.approx(6 / 4)
    s.ez[1, 3, 1] = s.hx[1, 3, 1] = 1
    s.ex[2, 2, 1] = s.hy[2, 2, 1] = 1
    assert read(s) / reference == pytest.approx((6 + 8 - 3) / 4)
    s.ey[1, 2, 2] = s.hz[1, 2, 2] = 1
    assert read(s) / reference == pytest.approx((8 - 3) / 4)


def test_equal_widths_keep_cubic_ratio():
    read, s = _reader(([1] * 5,) * 3, (1, 1, 1), (4, 4, 4))
    s.ey[4, 1:4, 1:4] = 2
    s.hz[4, 1:4, 1:4] = 3
    s.ez[2, 1, 2] = s.hx[2, 1, 2] = 2
    peak = read(s)
    s.ey.fill(0)
    assert read(s) / peak == -4 / (9 * 6 - 4)


@pytest.mark.parametrize("n", [6, 12, 18])
@pytest.mark.parametrize("reverse", [False, True])
def test_equal_physical_faces(n, reverse):
    """In float64: a float32 sum of 2592 equal terms may round by 1.5e-4 of itself."""
    nx, ny, nz = n, 2 * n, 4 * n
    widths = tuple([24 / m] * (m + 1) for m in (nx, ny, nz))
    with jax.enable_x64(True):
        read, s = _reader(widths, (0, 0, 0), (nx, ny, nz), dtype=np.float64)
        a, b = (0.002, 1.) if reverse else (1., 0.002)
        s.ey[nx, :ny, :nz] = s.hz[nx, :ny, :nz] = np.sqrt(a)
        px = read(s)
        s.ey.fill(0)
        s.ex[:nx, :ny, nz] = s.hy[:nx, :ny, nz] = np.sqrt(b)
        pz = read(s)
    assert (px / pz if reverse else pz / px) == pytest.approx(0.002, rel=2e-6)


@pytest.mark.parametrize("tm", [False, True])
def test_invariant_sides_and_periodic_span(tm):
    widths = ([1] * 5, [1] * 5, [1])
    low, high = (1, 1, 0), (4, 4, 0)
    read, s = _reader(widths, low, high, two_d=True)
    if tm:
        s.ez[4, 2, 0], s.hy[4, 2, 0] = 1, -5
        s.ez[2, 1, 0], s.hx[2, 1, 0] = 1, 2
    else:
        s.ey[4, 2, 0], s.hz[4, 2, 0] = 1, 5
        s.ex[2, 1, 0], s.hz[2, 1, 0] = -1, 2
    assert read(s) == 3
    for top in (0, 1):
        period, _ = _reader(widths, low, (4, 4, top))
        assert period(s) == 3
    plane, wide = _reader(([1] * 5, [1] * 5, [1] * 2), low, high)
    for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
        getattr(wide, name)[:] = getattr(s, name)
    assert plane(wide) == 0


@pytest.mark.parametrize("n,e,h", [(1, 512, 256), (9, 410, 1.09)])
def test_mixed_faces_widen_before_product_and_net_sum(n, e, h):
    widths = ([1] * 3, [1] * n, [1] * n)
    read, s = _reader(widths, (0, 0, 0), (2, n, n), dtype=np.float16)
    s.ez[0] = s.ez[2] = e
    s.hy[0], s.hy[2] = h, -h
    expected = 2 * n * n * e * float(np.float16(h))
    assert read(s) == pytest.approx(expected, rel=1e-6)


def test_double_precision_net_survives_cancellation():
    with jax.enable_x64(True):
        read, s = _reader(([1] * 3, [1], [1]), (0, 0, 0), (2, 1, 1), dtype=np.float64)
        s.hy[0] = s.hy[2] = 1
        s.ez[0], s.ez[2] = 1 + 2.0**-32, 1
        assert read(s) == 2.0**-32


@pytest.mark.parametrize("invalid", [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("in_peak", [True, False])
def test_nonfinite_flux_cannot_certify_decay(invalid, in_peak):
    rule = FluxStop(thr=1e-3, min_steps=0, interval=10, consecutive=2, n_end=1)
    rule.check(10, lambda: 1.)
    if in_peak:
        rule.peak = invalid
    with pytest.raises(RfxRefusal, match="radiated.flux.*step 20"):
        rule.check(20, lambda: 0. if in_peak else invalid)


def _flux_checks(cap, between_checks):
    samples = np.zeros(cap, dtype=np.float32)
    samples[9], samples[34] = 1., between_checks
    rule = FluxStop(.1, 0, 10, 2, 1, env_checks=1)
    side_step = (lambda carry, xs, extra: {"fdtd": xs[0]}, lambda n: samples[n:n + 1], None)
    ahead = make_power_ahead(lambda x: x, side_step, rule.interval, cap)
    for count in range(rule.interval, cap + 1, rule.interval):
        sample = samples[count - 1]
        if rule.check(count, lambda: sample, lambda: ahead({"fdtd": sample}, count)) is not None:
            break
    return rule


def test_flux_cap_needs_complete_confirmation():
    for cap, pulse in [(40, 1.), (39, 0.)]:
        rule = _flux_checks(cap, pulse)
        result = finish_decay(rule, cap).values
        assert result["criterion"] == "cap"
        assert result["reached"] == 0.
        assert rule.history == [1.] + [0.] * (cap // 10 - 1)


def test_flux_missing_confirmation_cannot_certify_decay():
    rule = FluxStop(.1, 0, 10, 2, 1, env_checks=1)
    rule.check(10, lambda: 1.)
    rule.check(20, lambda: 0.)
    assert rule.check(30, lambda: 0.) is None


def test_flux_veto_restarts_consecutive_checks():
    rule = _flux_checks(60, 1.)
    assert rule.stop == 50
    assert finish_decay(rule, rule.stop).values["criterion"] == "threshold"


def test_flux_confirmation_rejects_nonfinite_power():
    for bad_power in (np.nan, np.inf, -np.inf):
        with pytest.raises(RfxRefusal, match="radiated flux.*nonfinite.*step 30"):
            _flux_checks(40, bad_power)


def _stop(result):
    return next(d.values for d in result.diagnostics if d.code == "until_decay.stop")


@pytest.mark.slow
@pytest.mark.parametrize("threshold,cap,expected", [
    (1e-4, 708, 708), (1e-4, 900, 780), (1e-3, 900, 456)])
def test_graded_load_stop(threshold, cap, expected):
    with jax.enable_x64(True):
        sim = rfx.Simulation(domain=(.016, .012, .012), freq_max=10e9, dx=.0005,
                             dy_profile=np.full(12, .001), dz_profile=np.full(6, .002),
                             boundary="cpml", cpml_layers=8, precision="float64")
        sim.add_source((.008, .006, .006), "ex", amplitude_kind="current",
                       waveform=rfx.GaussianPulse(7.5e9, bandwidth=.95, amplitude=1e-9))
        sim.add_lumped_rlc((.011, .006, .006), "ez", R=7500., L=90e-9, topology="parallel")
        sim.add_probe((.011, .006, .006), "ez")
        record = _stop(sim.run(until_decay=threshold, decay_max_steps=cap, decay_check_interval=12,
                               radiated_flux_box=((.004, .003, .002), (.012, .009, .010))))
    assert record["stop_step"] == expected
    if cap == 708:
        assert record["criterion"] == "cap"
        assert record["reached"] == pytest.approx(1.6147554e-4, rel=2e-5)
    else:
        assert record["criterion"] == "threshold"
        assert record["reached"] < threshold


@pytest.mark.slow
@pytest.mark.parametrize("mode,component,expected", [
    ("2d_tmz", "ez", 360), ("2d_tez", "ey", 360), ("3d", "ez", 440)])
def test_in_plane_decay_matches_fixed_record(mode, component, expected):
    boundary = BoundarySpec(x="cpml", y="cpml", z="periodic") if mode == "3d" else "cpml"
    with jax.enable_x64(True):
        sim = rfx.Simulation(freq_max=10e9, domain=(.024, .018, .001), dx=.001,
                             mode=mode, boundary=boundary, cpml_layers=8, precision="float64")
        sim.add_source((.012, .009, 0.), component, amplitude_kind="current",
                       waveform=rfx.GaussianPulse(6e9, bandwidth=.9, amplitude=1e-9))
        sim.add_probe((.018, .009, 0.), component)
        box = ((.006, .004, 0.), (.018, .014, .001))
        record = _stop(sim.run(until_decay=1e-3, decay_check_interval=10,
                               decay_max_steps=900, radiated_flux_box=box))
        fields = ("ez", "hx", "hy") if component == "ez" else ("hz", "ey", "ex")
        fixed = sim.run(n_steps=expected, snapshot=rfx.SnapshotSpec(interval=10, components=fields))
    assert fixed.grid.shape == (41, 35, 1)
    a, b, c = (np.asarray(fixed.snapshots[f])[..., 0] for f in fields)
    sx, sy = (-a * c, a * b) if component == "ez" else (a * b, -a * c)
    p = np.abs((sx[:, 26, 12:22] - sx[:, 14, 12:22]).sum(1)
               + (sy[:, 14:26, 22] - sy[:, 14:26, 12]).sum(1))
    assert p.max() > 0
    assert p[-5:].max() < 1e-3 * p[:-1].max()
    assert record["criterion"] == "threshold"
    assert record["stop_step"] == record["echo_ready_step"] == expected
    assert record["reached"] == pytest.approx(p[-4:].max() / p.max(), rel=1e-5, abs=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("n,precision,cap", [(8, "mixed", 1000), (9, "mixed", 1000),
                                              (9, "mixed", 410), (10, "float32", 1000)])
def test_periodic_sheet_stop(n, precision, cap):
    w = n * .001
    sim = rfx.Simulation(domain=(.024, w, w), dx=.001, freq_max=10e9,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"),
                         cpml_layers=8, precision=precision)
    sim.add_material("screen", eps_r=1., sigma=50.)
    for x in (.003, .020):
        sim.add(rfx.Box((x, 0., 0.), (x + .001, w, w)), material="screen")
    pulse = rfx.GaussianPulse(6e9, bandwidth=.95, amplitude=2e-6)
    for j, k in product(range(n), repeat=2):
        sim.add_source((.012, j * .001, k * .001), "ez", waveform=pulse, amplitude_kind="current")
    sim.add_probe((.015, 0., 0.), "ez")
    record = _stop(sim.run(until_decay=.001, decay_check_interval=10, decay_max_steps=cap,
                           radiated_flux_box=((.008, 0., 0.), (.016, w, w))))
    if cap == 410:
        assert record["criterion"] == "cap"
        in_double_precision = .02348613
        assert record["reached"] == pytest.approx(in_double_precision, rel=2e-4)
    else:
        assert record["criterion"] == "threshold"
        assert record["stop_step"] == 720
        assert 0 < record["reached"] < .001
