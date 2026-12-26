"""The shorted TEM line pins the unseen-echo identification limit."""

from functools import lru_cache
import sys
import warnings

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation, Sphere
from rfx.measurement.echo_bound import echo_delay_bound_on_grid
from rfx.measurement.record_end import echo_delay_bound, with_echo_bound
from rfx.ringdown import RingdownSpec


RULE = "the record ends less than 2.05 longest round trips"
C0 = 299792458.0


def shorted_line():
    """A 1 mm grid resolves a port at 10 mm and the short at 320 mm."""
    sim = Simulation(freq_max=14e9, domain=(.340, .003, .002), dx=1e-3,
                     boundary=dict(x="cpml", y="pmc", z="pec"), cpml_layers=8)
    sim.add(Box((.320, 0, 0), (.340, .003, .002)), material="pec")
    sim.add_port(position=(.010, .001, 0), component="ez", impedance=50.,
                 extent=.002, waveform=GaussianPulse(f0=8e9, bandwidth=1.0))
    return sim


@lru_cache(maxsize=None)
def run_record(n):
    """Retain each measured main record for its forward completion's bins."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shorted_line().run(n_steps=n, skip_preflight=True)


def test_bound_and_round_trip_are_read_from_realized_cells(capsys):
    """The domain bound is 2.2684 ns and covers the 2.0681 ns physical return."""
    sim = shorted_line()
    grid = sim._build_realized_grid()
    bound = echo_delay_bound(grid, sim=sim)
    lengths = []
    for axis in "xyz":
        cells = np.asarray(grid.cells(axis), dtype=np.float64)
        lo, hi = getattr(grid, f"pad_{axis}_lo"), getattr(grid, f"pad_{axis}_hi")
        lengths.append(np.sum(cells[lo:len(cells) - hi - 1]))
    distance = np.linalg.norm(lengths)
    rounded = np.float32(distance)
    expected_distance = (np.nextafter(rounded, np.float32(np.inf))
                         if rounded < distance else rounded)
    assert bound['D'] == expected_distance
    assert bound['n_max'] == np.nextafter(np.float32(1.), np.float32(np.inf)) and bound['g'] == 1.
    assert bound['tau_max'] == pytest.approx(2.2684e-9, rel=1e-4)
    port_index = grid.index_of('x', .010)
    short_index = grid.index_of('x', .320)
    distance = grid.node_of('x', short_index) - grid.node_of('x', port_index)
    physical_return = 2 * distance / C0
    assert physical_return == pytest.approx(2.0681e-9, rel=1e-4)
    assert bound['tau_max'] >= physical_return
    with capsys.disabled():
        print(f"echo bound: {bound}; 2L/c={physical_return * 1e9:.9g} ns", flush=True, file=sys.stderr)


def test_realized_bound_reuses_declared_index_and_group_factor():
    """New host widths replace only the extent and delay of a plan's bound."""
    sim = shorted_line()
    grid = sim._build_realized_grid()
    realized = echo_delay_bound(grid, sim=sim)
    plan_bound = dict(tau_max=2 * .020 * 2. / (C0 * .5), D=.020, n_max=2., g=.5)
    original = dict(plan_bound)
    rebound = echo_delay_bound_on_grid(grid, plan_bound)
    assert rebound['D'] == realized['D']
    assert rebound['n_max'] == 2. and rebound['g'] == .5
    assert rebound['tau_max'] <= 4 * realized['tau_max']
    assert plan_bound == original


def test_realized_bound_preserves_a_plan_refusal():
    """A declaration refusal survives even when the realized grid is unavailable."""
    refused = dict(tau_max=None, D=None, n_max=None, g=None,
                   reason='cannot judge: a waveguide read bin is at or below cutoff')
    assert echo_delay_bound_on_grid(None, refused) is refused


def test_echo_bound_refusal_reason_is_independent_of_trace_argument_names():
    """Live material and widths now produce the same numerical device tree."""
    import jax
    import jax.numpy as jnp
    from rfx.core.yee import init_materials
    from rfx.measurement.echo_bound import realized_echo_bound
    sim = Simulation(freq_max=20e9, domain=(.012, .011, .005), dx=.001,
                     boundary='pec', dx_profile=np.full(12, .001))
    grid = sim._build_realized_grid()
    def model(scale):
        live = grid._replace(dx_arr=jnp.asarray(grid.dx_arr) * scale, dx_arr_f64=None)
        mats = init_materials(grid.shape)._replace(eps_r=jnp.full(grid.shape, scale))
        return realized_echo_bound(live, mats)
    first = jax.jit(model)(jnp.float32(1.))
    second = jax.jit(lambda value: model(value))(jnp.float32(1.))
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_traced_step_refuses_only_until_a_realized_host_step_is_available():
    """A host judge uses the supplied solver step and returned bound."""
    from types import SimpleNamespace
    from rfx.ringdown._echo import close_completion
    bound = dict(D=np.array(.02), g=np.array(1.), n_max=np.float32(1.), tau_max=np.float32(2e-10))
    plan = SimpleNamespace(echo_bound=bound, echo_dt=None, n_steps=600, n_start=300)
    output = np.ones(1)
    refused, _, failure = close_completion(plan, output)
    assert failure.message == 'cannot judge: echo delay bound solver step is traced'
    judged, _, failure = close_completion(plan, output, dt=2e-12)
    assert failure is None and np.isfinite(judged).all()
    plan.n_steps, plan.n_start = 2, 1
    short, _, failure = close_completion(plan, output, dt=2e-12)
    assert RULE in failure.message and np.isnan(short).all()
    assert np.isnan(refused).all()


def test_traced_profile_has_a_conservative_requirement():
    """The sum error margin replaces an unstable exactly-edge judgement."""
    import jax
    import jax.numpy as jnp
    from rfx.core.yee import init_materials
    from rfx.measurement.echo_bound import realized_echo_bound
    sim = Simulation(freq_max=20e9, domain=(.012, .011, .005), dx=.001,
                     boundary='pec', dx_profile=np.full(12, .001))
    grid = sim._build_realized_grid()
    def bound(delta):
        widths = jnp.asarray(grid.dx_arr).at[3].add(delta).at[4].add(-delta)
        live = grid._replace(dx_arr=widths, dx_arr_f64=None)
        return realized_echo_bound(live, init_materials(grid.shape)._replace(
            eps_r=jnp.full(grid.shape, 4.)))
    result = jax.jit(bound)(jnp.float32(.000125))
    required = 2.05 * 2 * np.linalg.norm([.012, .011, .005]) * 2 / C0
    actual = 2.05 * float(result['tau_max'])
    unit = np.finfo(np.float32).eps / 2
    count = 12 + 11 + 5
    gamma = 5 * unit + (count + 2) * unit**2
    margin = (1 + 2 * unit)**6 / (1 - gamma) - 1
    assert required <= actual <= required * (1 + margin)


def assembled_bound(sim, freqs=None):
    """The runners' own reader on this declaration's materials and poles."""
    from rfx.measurement.echo_bound import runner_echo_bound
    grid = sim._build_realized_grid()
    materials, debye, lorentz = sim._assemble_materials(grid)[:3]
    return runner_echo_bound(sim, grid, materials, freqs=freqs, debye=debye, lorentz=lorentz)


def test_drude_interior_does_not_raise_the_echo_index():
    """The background index is finite even when the delay is unbounded."""
    from rfx.materials.lorentz import drude_pole

    eps_inf, mu_r = 2.25, 1.44
    sim = Simulation(freq_max=8e9, domain=(.018, .012, .012), dx=.003, boundary='pec')
    sim.add_material('conductor', eps_r=eps_inf, mu_r=mu_r,
                     lorentz_poles=[drude_pole(2 * np.pi * 3e9, 2.300874e8)])
    sim.add(Box((0., 0., 0.), (.018, .012, .012)), material='conductor')
    bound = assembled_bound(sim)
    assert np.isposinf(bound['tau_max']) and np.isfinite(bound['n_max'])
    assert np.isposinf(echo_delay_bound_on_grid(sim._build_realized_grid(), bound)['tau_max'])
    expected = np.nextafter(np.sqrt(np.float32(eps_inf) * np.float32(mu_r)), np.float32(np.inf))
    assert bound['n_max'] == expected


def test_undamped_lorentz_resonance_in_the_read_band_refuses_the_bound():
    """A lossless resonance has no finite index even between the read bins."""
    from rfx.materials.lorentz import lorentz_pole

    sim = Simulation(freq_max=8e9, domain=(.018, .012, .012), dx=.003, boundary='pec')
    sim.add_material('resonant', eps_r=2.,
                     lorentz_poles=[lorentz_pole(1., 2 * np.pi * 3e9, 0.)])
    sim.add(Box((0., 0., 0.), (.018, .012, .012)), material='resonant')
    with pytest.raises(ValueError, match='undamped Lorentz resonance lies inside the read band'):
        assembled_bound(sim, freqs=[2e9, 4e9])


@pytest.mark.parametrize('n', [4232, 3200])
def test_unseen_echo_pass_is_refused(n, capsys):
    """Both wrong-pass records become undetermined with the closing reason and NaN dB."""
    result = run_record(n)
    row = result.settling_witness
    with capsys.disabled():
        print(f"settling n={n}: {row['status']}: {row['reason']}", flush=True, file=sys.stderr)
    assert row['status'] == 'undetermined', row
    assert RULE in row['reason'] and 'cannot judge: ' in row['reason'], row
    assert np.isnan(result.settling_db) and np.isnan(row['db'])
    assert row['echo_bound']['tau_max'] == pytest.approx(2.2684e-9, rel=1e-4)
    assert row['status_per_entry'] and set(row['status_per_entry'].values()) == {'undetermined'}
    assert all(group['status'] == 'undetermined' and RULE in group['reason']
               for group in row.get('runs', [row]))


def test_record_above_bound_keeps_the_tail_judgement(capsys):
    """At 4900 steps the tail check supplies the verdict, without the closing reason."""
    row = run_record(4900).settling_witness
    with capsys.disabled():
        print(f"settling n=4900: {row['status']}: {row['reason']}", flush=True, file=sys.stderr)
    assert row['status'] in {'pass', 'fail', 'undetermined'}
    assert RULE not in row['reason']
    assert not row.get('echo_bound_refused')


@pytest.mark.parametrize('n', [4232, 4900])
def test_forward_completion_uses_the_same_window_bound(n, capsys):
    """4232 steps refuse completion with NaN spectra; 4900 steps reach its own check."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = shorted_line().forward(n_steps=n, ringdown=RingdownSpec(),
                                        port_s11_freqs=run_record(n).freqs, skip_preflight=True)
    completion = result.ringdown
    report = completion.report
    reason = report.failure or ''
    with capsys.disabled():
        print(f"completion n={n}: completed={report.completed}: {reason}", flush=True, file=sys.stderr)
    if n == 4232:
        assert not report.completed and 'cannot judge: ' in reason and RULE in reason
        assert np.isnan(np.asarray(completion.s_params)).all()
        assert np.isnan(np.asarray(completion.s_params_long)).all()
    else:
        assert RULE not in reason
        assert not any(w.name == 'echo_bound' for w in report.witnesses)


def test_synthetic_record_keeps_its_verdict_without_geometry():
    """A direct synthetic-record call explicitly reports an unchecked echo bound."""
    from rfx.measurement.settling import settling_db_from_named_records
    from tests.contracts.test_settling_witness_per_bin_tail import DT, BINS, SOURCE_END, modes

    db, row = settling_db_from_named_records(
        [('modes', modes(6000))], dt=DT, freqs=BINS, freq_max=1.,
        source_end_index=SOURCE_END, return_detail=True)
    assert row['status'] == 'pass' and np.isfinite(db)
    assert row['echo_bound'] is None


def test_each_coverage_demoted_row_uses_its_own_window():
    """Closing a short covered pass preserves its reason and a longer entry's pass."""
    from rfx.measurement.coverage import AccumulatorCoverage, with_coverage

    short = dict(status='pass', db=-60., reason='', window_starts={10: (5, 2)},
                 status_per_entry={'short': 'pass'})
    long = dict(status='pass', db=-60., reason='', window_starts={100: (50, 25)},
                status_per_entry={'long': 'pass'})
    combined = dict(short, runs=[short, long], groups=[short, long])
    coverage = AccumulatorCoverage((('box', 12, 10, 'cannot judge: uncovered box'),))
    db, combined = with_coverage(-60., combined, coverage)
    db, row = with_echo_bound(db, combined, dict(tau_max=4., D=1., n_max=1., g=1.), 1.)
    assert row['status'] == 'undetermined' and np.isnan(db)
    assert row['reason'].startswith('cannot judge: uncovered box; ')
    assert RULE in row['reason']
    assert row['status_per_entry'] == {'short': 'undetermined', 'long': 'pass'}
    assert row['groups'][0]['status'] == 'undetermined'
    assert row['groups'][1]['status'] == 'pass'


def plate_box(plate, graded):
    """A 48 mm PEC plate in a closed 120 mm box, drawn as a sheet or one cell thick."""
    kwargs = dict(dz_profile=np.full(40, 3e-3)) if graded else {}
    sim = Simulation(freq_max=6e9, domain=(.12, .12, .12), dx=3e-3, boundary="pec",
                     snap="declared", **kwargs)
    top = .060 if plate == "sheet" else .063
    sim.add(Box((.036, .036, .060), (.084, .084, top)), material="pec")
    sim.add_source(position=(.06, .06, .030), component="ez",
                   waveform=GaussianPulse(f0=3e9, bandwidth=1.0))
    sim.add_probe(position=(.045, .06, .090), component="ez")
    return sim


@pytest.mark.parametrize("graded", [False, True])
def test_sheet_scene_gets_the_bound_run_attaches(graded):
    """A record sized from the helper on a PEC-sheet scene uses run()'s own bound."""
    sheet = plate_box("sheet", graded)
    bound = echo_delay_bound(sheet._build_realized_grid(), sim=sheet)
    assert bound.get("reason") is None
    volume = plate_box("volume", graded)
    volume_bound = echo_delay_bound(volume._build_realized_grid(), sim=volume)["tau_max"]
    assert 0 <= float(bound["tau_max"]) - float(volume_bound) <= 3e-3 / C0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sheet.run(n_steps=40, skip_preflight=True, compute_s_params=False)
    assert bound["tau_max"] >= result.settling_echo_bound["tau_max"]


def closed_sheet_box(*materials):
    """A 30 mm closed PEC box with a PEC sheet; each material fills its own block."""
    sim = Simulation(freq_max=10e9, domain=(.030, .030, .015), dx=1e-3, boundary="pec",
                     snap="declared")
    for i, (name, kwargs) in enumerate(materials):
        sim.add_material(name, **kwargs)
        x = .002 + .014 * i
        sim.add(Box((x, .002, .002), (x + .010, .028, .006)), material=name)
    sim.add(Box((.008, .008, .010), (.022, .022, .010)), material="pec")
    return sim


def point_source(sim):
    sim.add_source(position=(.015, .015, .008), component="ez",
                   waveform=GaussianPulse(f0=5e9, bandwidth=1.0))
    sim.add_probe(position=(.010, .020, .012), component="ez")
    return sim


def test_sheet_scene_bound_covers_every_run():
    """Dielectric and magnetic blocks beside a sheet: no run judges with a longer bound."""
    sim = point_source(closed_sheet_box(("d", dict(eps_r=9.)), ("mag", dict(mu_r=4.))))
    bound = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    assert bound.get("reason") is None
    for entry, kwargs in ((sim.run, {}), (sim.run, dict(subpixel_smoothing=True)), (sim.forward, {})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = entry(n_steps=4, skip_preflight=True, **kwargs)
        assert bound["tau_max"] >= result.settling_echo_bound["tau_max"], (entry.__name__, kwargs)


def lorentz_block():
    from rfx.materials.lorentz import LorentzPole
    w0 = 2 * np.pi * 8e9
    return ("m", dict(eps_r=2., lorentz_poles=[LorentzPole(omega_0=w0, delta=2 * np.pi * 1e9,
                                                          kappa=w0**2)]))


def with_port(sim):
    sim.add_port(position=(.015, .015, .007), component="ez", impedance=50.,
                 waveform=GaussianPulse(f0=5e9, bandwidth=1.0))
    return sim


def with_rlc(sim):
    sim.add_lumped_rlc(position=(.005, .025, .008), component="ez", C=1e-12)
    return point_source(sim)


@pytest.mark.parametrize("scene, named", [
    (lambda: with_port(closed_sheet_box()), "impedance ports"),
    (lambda: point_source(closed_sheet_box(lorentz_block())), "dispersive media"),
    (lambda: with_rlc(closed_sheet_box()), "lumped RLC elements"),
], ids=["impedance-port", "lorentz-medium", "lumped-rlc"])
def test_sheet_scene_with_runner_inputs_is_refused_by_name(scene, named):
    """Where a run builds inputs the declaration does not hold, the helper names them and the route."""
    sim = scene()
    reason = echo_delay_bound(sim._build_realized_grid(), sim=sim)["reason"]
    assert f"a scene with a PEC sheet or wire and {named}" in reason
    assert "settling_echo_bound" in reason


def closed_box(graded, size=(.030, .020, .016), **kwargs):
    """A closed metal box of 1 mm cells, without any PEC sheet."""
    if graded:
        kwargs["dz_profile"] = np.full(int(round(size[2] / 1e-3)), 1e-3)
    return Simulation(freq_max=10e9, domain=size, dx=1e-3, **{"boundary": "pec", **kwargs})


def guide_port(graded):
    sim = closed_box(graded, (.060, .020, .016), boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=8)
    sim.add_waveguide_port(.012, direction="+x", mode=(1, 0), mode_type="TE", f0=8.1e9,
                           freqs=np.array([8e9, 8.2e9]))
    return sim


def coax_port(graded):
    sim = closed_box(graded, (.030, .020, .060), boundary="cpml", cpml_layers=8)
    return sim.add_coaxial_port((.0065, .0065, .004), face="top", pin_length=0.)


def blocks(sim, *materials):
    for i, (name, kwargs) in enumerate(materials):
        sim.add_material(name, **kwargs)
        sim.add(Box((.002 + .014 * i, .002, .002), (.012 + .014 * i, .018, .006)), material=name)
    return sim


def port_beside_lorentz(graded):
    sim = blocks(closed_box(graded), lorentz_block())
    sim.add_flux_monitor(axis="x", coordinate=.020, freqs=np.array([3e9]))
    return with_port(sim)


def capacitor_in_dielectric(graded):
    sim = blocks(closed_box(graded), ("d", dict(eps_r=2.6)))
    sim.add_lumped_rlc(position=(.006, .010, .004), component="ez", C=100e-9)
    sim.add_source(position=(.015, .010, .008), component="ez", waveform=GaussianPulse(f0=5e9, bandwidth=1.0))
    return sim


def port_and_dielectric(graded):
    return with_port(blocks(closed_box(graded), ("d", dict(eps_r=9.))))


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("scene, refused", [
    (guide_port, "waveguide ports"), (coax_port, "coaxial ports"),
    (port_beside_lorentz, "dispersive media"), (capacitor_in_dielectric, "lumped RLC elements"),
    (port_and_dielectric, None),
], ids=["waveguide-port", "coaxial-port", "lorentz-medium", "lumped-capacitor", "lumped-port"])
def test_helper_never_gives_less_than_the_run_judges_with(scene, refused, graded):
    """A record sized from the helper is long enough for the run, or the helper names what only a run knows."""
    sim = scene(graded)
    bound = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        judged = sim.run(n_steps=4, skip_preflight=True).settling_echo_bound
    assert judged["tau_max"] > 0
    if refused is None:
        assert bound["tau_max"] >= judged["tau_max"]
    else:
        assert f"a scene with {refused}" in bound["reason"] and "settling_echo_bound" in bound["reason"]


def test_helper_covers_a_smoothed_run_of_separate_blocks():
    """eps_r 9 and mu_r 4 in separate blocks: smoothing judges with their product, 1.8 against 0.9 ns."""
    sim = point_source(blocks(closed_box(False), ("d", dict(eps_r=9.)), ("mag", dict(mu_r=4.))))
    bound = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        judged = sim.run(n_steps=4, skip_preflight=True, subpixel_smoothing=True).settling_echo_bound
    assert bound["tau_max"] >= judged["tau_max"]


@pytest.mark.parametrize("eps", [2.2, 4.4, 9.7, 11.3])
def test_sheet_scene_bound_equals_a_compiled_forward(eps):
    """A jit forward() over the declared material value forms the same delay as the helper."""
    import jax

    def scene(value):
        return point_source(closed_sheet_box(("d", dict(eps_r=value))))

    sim = scene(np.float32(eps))
    bound = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = jax.jit(lambda e: scene(e).forward(n_steps=4, skip_preflight=True).settling_echo_bound)(
            np.float32(eps))
    assert bound["tau_max"] == compiled["tau_max"]


@pytest.mark.xfail(not __import__("jax").config.jax_enable_x64, strict=True, raises=AssertionError,
                   reason="#3426: with x64 off a traced radius realizes rim cells the declared one does not")
def test_jit_over_a_sphere_radius_stays_within_the_helper_bound():
    """Two mu_r 4 rim cells enter a jit forward() over the radius and not the declaration."""
    import jax

    def scene(radius):
        sim = point_source(closed_sheet_box())
        sim.add_material("mag", mu_r=4.)
        sim.add_material("outer", eps_r=1.)
        sim.add(Sphere((.006, .0055, .0055), radius), material="mag")
        sim.add(Box((.004, .002, .002), (.008, .009, .009)), material="outer")
        return sim

    radius = np.float32(.0025)
    sim = scene(radius)
    bound = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    if bound.get("reason") is not None:
        pytest.fail(bound["reason"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = jax.jit(lambda r: scene(r).forward(n_steps=4, skip_preflight=True).settling_echo_bound)(radius)
    assert bound["tau_max"] >= compiled["tau_max"]


def test_helper_is_refused_under_a_trace_and_reads_a_custom_shape_as_the_runs_do():
    """Eager, the helper covers the runs on a custom shape; under jit it is refused by name."""
    import jax
    import jax.numpy as jnp
    from rfx.geometry.csg import _grid_coords

    class Ripple:
        def bounding_box(self):
            return ((.0016480503, .004, .002), (.009, .005, .006))

        def mask(self, grid):
            return self.mask_on_coords(*_grid_coords(grid))

        def mask_on_coords(self, x, y, z):
            x, y, z = map(jnp.asarray, (x, y, z))
            edge = .0046480503 + .003 * jnp.sin(y * jnp.float32(2 * np.pi / .008))
            xy = (x[:, None] < .009) & (x[:, None] > edge[None, :]) & (y >= .004) & (y < .005)
            return xy[:, :, None] & (z >= .002) & (z < .006)

    sim = point_source(closed_sheet_box())
    sim.add_material("mag", mu_r=4.)
    sim.add_material("outer", eps_r=1.)
    sim.add(Ripple(), material="mag")
    sim.add(Box((.004, .004, .002), (.009, .005, .006)), material="outer")
    grid = sim._build_realized_grid()
    bound = echo_delay_bound(grid, sim=sim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for compiled in (False, True):
            entry = lambda: sim.forward(n_steps=4, skip_preflight=True).settling_echo_bound
            run = jax.jit(entry)() if compiled else entry()
            assert bound["tau_max"] >= run["tau_max"], compiled
    with pytest.raises(NotImplementedError, match="refused inside jax.jit.*settling_echo_bound"):
        jax.jit(lambda: echo_delay_bound(grid, sim=sim))()


@pytest.mark.parametrize("folding", ["config", "region"])
def test_helper_refusal_holds_when_jax_folds_constants(folding):
    """eager_constant_folding makes a constant concrete inside jit; the refusal must still fire."""
    import jax

    sim = with_port(closed_sheet_box())
    grid = sim._build_realized_grid()

    def call():
        if folding == "region":
            with jax.ensure_compile_time_eval():
                return echo_delay_bound(grid, sim=sim)
        return echo_delay_bound(grid, sim=sim)

    before = jax.config.eager_constant_folding if folding == "config" else None
    try:
        if folding == "config":
            jax.config.update("eager_constant_folding", True)
        with pytest.raises(NotImplementedError, match="refused inside jax.jit"):
            jax.jit(call)()
    finally:
        if folding == "config":
            jax.config.update("eager_constant_folding", before)


@pytest.mark.parametrize("eps", [-2., 0., float("nan")])
def test_sheet_scene_with_a_nonpositive_shape_is_refused_by_name(eps):
    """An overwritten block of eps_r -2, 0 or NaN leaves the smoothed bound undefined: refused, never NaN."""
    sim = point_source(closed_sheet_box(("base", dict(eps_r=eps))))
    sim.add_material("fill", eps_r=2.)
    sim.add(Box((.002, .002, .002), (.012, .028, .006)), material="fill")
    reason = echo_delay_bound(sim._build_realized_grid(), sim=sim)["reason"]
    assert "a smoothing shape whose eps_r is not a positive number" in reason and "settling_echo_bound" in reason


def test_a_nan_bound_cannot_pass_a_record():
    """A NaN delay compares False with every window; the judgement must not read that as long enough."""
    row = dict(status="pass", db=-60., reason="", window_starts={10: (5, 2)}, status_per_entry={"A": "pass"})
    db, actual = with_echo_bound(-60., row, dict(tau_max=float("nan"), D=1., n_max=float("nan"), g=1.), 1.)
    assert actual["status"] == "undetermined" and np.isnan(db)
    assert "echo delay bound is NaN" in actual["reason"]
