"""Material sweeps must match fresh scalar builds and keep each row's parameter."""

import jax.numpy as jnp
import numpy as np
import pytest

import rfx
import rfx.vmap_sweep as sweep
from tests._x64_compat import enable_x64


MESHES = [(.0015, 24), (.001, 36), (.00075, 48)]


def _cube(dx, name, *, eps_r=None, sigma=0., insert=False):
    sim = rfx.Simulation(domain=(.024,) * 3, freq_max=2e9, dx=dx, boundary="pec")
    if eps_r is not None:
        sim.add_material(name, eps_r=eps_r, sigma=sigma)
    sim.add(rfx.Box((.003,) * 3, (.021,) * 3), material=name)
    if insert:
        sim.add_material("insert", eps_r=4.)
        sim.add(rfx.Box((.009, .003, .003), (.021,) * 3), material="insert")
    point = (.015 if insert else .012, .012, .012)
    sim.add_source(point, "ez", amplitude_kind="current",
                   waveform=rfx.CustomWaveform(lambda t: 1e-9 * jnp.exp(-t / 3e-11)))
    sim.add_probe(point, "ez")
    if insert:
        sim.add_probe((.006, .012, .012), "ez")
    return sim


def _check_probes(actual, reference, dx, eps_r, sigma=0.):
    dt = float(reference.dt)
    first = 1e-9 * dt / ((8.8541878128e-12 * eps_r + sigma * dt / 2) * dx**3)
    np.testing.assert_allclose(actual[0, 0], first, rtol=0., atol=9 * np.spacing(np.float32(first)))
    expected = np.asarray(reference.time_series)
    assert actual.shape == expected.shape
    for trace, ref in zip(actual.T, expected.T, strict=True):
        peak = np.float32(np.max(np.abs(ref)))
        assert peak > 0
        np.testing.assert_allclose(trace, ref, rtol=0., atol=9 * np.spacing(peak))


def _no_fallback(*args, **kwargs):
    pytest.fail("The unmonitored dielectric cube must use the batched scan")


def _export_after_reuse(result, buffer, values, path):
    buffer[:] = buffer[::-1].copy()
    expected = np.asarray(values, dtype=buffer.dtype)
    assert result.param_values.dtype == expected.dtype
    np.testing.assert_array_equal(result.param_values, expected)
    with np.load(rfx.export_training_data(result, output_path=path)) as archive:
        np.testing.assert_array_equal(archive["inputs"], expected[:, None])
        return archive["outputs"]


def test_serial_export_and_pareto_keep_original_materials_after_input_reuse(tmp_path):
    dx = .0015
    values = [2., 4., 8.]
    buffer = np.array(values, dtype=np.float32)
    result = rfx.parametric_sweep(
        lambda value: _cube(dx, "host", eps_r=value), "eps_r", buffer, n_steps=1,
    )
    traces = _export_after_reuse(result, buffer, values, tmp_path / "serial.npz")
    dt = .99 * dx / (np.sqrt(3.) * 299792458.)
    first = 1e-9 * dt / (8.8541878128e-12 * dx**3 * np.asarray(values))
    np.testing.assert_allclose(traces[:, 0, 0], first, rtol=5e-7, atol=0)

    (winner,) = result.pareto_front(("peak_field",)).points
    assert winner.source_index == 2
    assert winner.id == "eps_r=8.0"
    assert winner.metadata == {"eps_r": 8.}
    np.testing.assert_allclose(winner.objectives, [first[2]], rtol=5e-7, atol=0)


@pytest.mark.parametrize("axis,component,dx,steps", [
    ("x", "ez", .0015, 640), ("y", "ex", .001, 960), ("z", "ey", .00075, 1280),
])
def test_named_dft_regions_share_a_plane(axis, component, dx, steps, monkeypatch):
    monkeypatch.setattr(sweep, "_sequential_fallback", _no_fallback)
    domain = (.012,) * 3
    normal = "xyz".index(axis)
    point = [.006] * 3
    point[normal] = .009
    source = point.copy()
    source[normal] = .003
    freqs = np.array([5e9, 7e9])
    center = round(.006 / dx)
    plane = dict(axis=axis, coordinate=point[normal], component=component, freqs=freqs)

    def make(eps_r):
        sim = rfx.Simulation(domain=domain, dx=dx, freq_max=9e9, boundary="pec")
        sim.add_material("fill", eps_r=eps_r, sigma=.8)
        sim.add(rfx.Box((0.,) * 3, domain), material="fill")
        sim.add_source(tuple(source), component, amplitude_kind="current",
                       waveform=rfx.GaussianPulse(f0=7e9, bandwidth=.75, amplitude=1e-9))
        sim.add_probe(tuple(point), component)
        sim.add_dft_plane_probe(**plane, name="full")
        return sim

    sim = make(2.)
    sim.add_dft_plane_probe(**plane, name="pixel", region=(center, center + 1, center, center + 1))
    sim.add_dft_plane_probe(**plane, name="window", region=(center - 1, center + 1, center, center + 3))
    batch = rfx.vmap_material_sweep(sim, "fill.eps_r", [2., 3.], n_steps=steps)
    assert batch.dft_planes["pixel"].shape == (2, 2, 1, 1)
    assert batch.dft_planes["window"].shape == (2, 2, 2, 3)
    for row, eps_r in enumerate((2., 3.)):
        scalar = make(eps_r).run(n_steps=steps)
        full = np.asarray(scalar.dft_planes["full"].accumulator)
        for name, expected in (
            ("full", full),
            ("pixel", full[:, center:center+1, center:center+1]),
            ("window", full[:, center-1:center+1, center:center+3]),
        ):
            actual = batch.dft_planes[name][row]
            assert actual.shape == expected.shape
            peaks = np.max(np.abs(expected), axis=(1, 2))
            assert np.all(np.isfinite(peaks) & (peaks > 0))
            assert np.all(np.max(np.abs(actual - expected), axis=(1, 2)) <= 1e-4 * peaks)
        dt = float(scalar.dt)
        t = (np.arange(steps) + 1) * dt
        direct = batch.time_series[row, :, 0] @ np.exp(-2j * np.pi * np.outer(t, freqs)) * dt
        np.testing.assert_allclose(batch.dft_planes["pixel"][row, :, 0, 0], direct, rtol=1e-4, atol=0.)


def test_sweep_rejects_a_region_outside_the_plane(monkeypatch):
    monkeypatch.setattr(sweep, "_sequential_fallback", _no_fallback)
    sim = _cube(.0015, "host", eps_r=2.)
    sim.add_dft_plane_probe(axis="x", coordinate=.012, component="ez",
                            freqs=np.array([1e9]), region=(0, 18, 4, 5))
    with pytest.raises(ValueError, match="DFT plane region"):
        rfx.vmap_material_sweep(sim, "host.eps_r", [2., 3.], n_steps=24)


@pytest.mark.parametrize("dx,steps", MESHES)
def test_later_insert_keeps_its_permittivity(dx, steps, monkeypatch):
    monkeypatch.setattr(sweep, "_sequential_fallback", _no_fallback)
    values = [2., 3., 4.]
    sim = _cube(dx, "host", eps_r=2., insert=True)
    batch = rfx.vmap_material_sweep(sim, "host.eps_r", values, n_steps=steps)
    for trace, eps_r in zip(batch.time_series, values, strict=True):
        reference = _cube(dx, "host", eps_r=eps_r, insert=True).run(n_steps=steps)
        _check_probes(trace, reference, dx, 4.)
    assert np.any(batch.time_series[0, :, 1] != batch.time_series[-1, :, 1])


@pytest.mark.parametrize("dx,steps", MESHES)
@pytest.mark.parametrize("name,field,initial,values", [
    ("ptfe", "eps_r", {}, [2.1, 4.2, 6.3]),
    ("block", "sigma", dict(eps_r=4.), [0., 2., 20.]),
    ("block", "sigma", dict(eps_r=4., sigma=2.), [0., 2., 20.]),
])
def test_monitor_preserves_global_targets(
    dx, steps, name, field, initial, values, monkeypatch, tmp_path,
):
    sim = _cube(dx, name, **initial)
    registry = sim._materials.copy()
    fast_input = np.array(values, dtype=np.float32)
    sequential_input = np.array(values, dtype=np.float64)
    with monkeypatch.context() as patch:
        patch.setattr(sweep, "_sequential_fallback", _no_fallback)
        batch = rfx.vmap_material_sweep(sim, field, fast_input, n_steps=steps)
        named = rfx.vmap_material_sweep(sim, f"{name}.{field}", values, n_steps=steps)
    sim.add_flux_monitor(axis="x", coordinate=.018, freqs=jnp.array([1e9]))
    with pytest.warns(UserWarning, match="Falling back to sequential"):
        monitored = rfx.vmap_material_sweep(sim, field, sequential_input, n_steps=steps)
    with pytest.warns(UserWarning, match="Falling back to sequential"):
        monitored_named = rfx.vmap_material_sweep(sim, f"{name}.{field}", values, n_steps=steps)
    assert sim._materials == registry
    fast_rows = _export_after_reuse(batch, fast_input, values, tmp_path / "batch.npz")
    sequential_rows = _export_after_reuse(
        monitored, sequential_input, values, tmp_path / "sequential.npz",
    )
    for i, value in enumerate(values):
        props = {**initial, field: value}
        reference = _cube(dx, name, **props).run(n_steps=steps)
        for row in (batch, named, monitored, monitored_named):
            _check_probes(row.time_series[i], reference, dx, **props)
        for traces in (fast_rows, sequential_rows):
            _check_probes(traces[i], reference, dx, **props)


def _layers(targets=(), **changes):
    sim = rfx.Simulation(domain=(.024,) * 3, freq_max=2e9, dx=.0015,
                         boundary="cpml", cpml_layers=4)
    specs = {
        "host": dict(eps_r=2.), "twin": dict(eps_r=2.), "buried": dict(eps_r=3.),
        "lossy": dict(eps_r=3., sigma=.02), "magnetic": dict(mu_r=2.),
        "metal": dict(sigma=1e6), "void": {},
    }
    for name, spec in specs.items():
        if name in targets:
            spec.update(changes)
        sim.add_material(name, **spec)
    for name, left, right in (
        ("buried", .003, .006), ("host", 0., .024), ("twin", .006, .018),
        ("host", .012, .015), ("void", .009, .012), ("lossy", .018, .021),
        ("magnetic", .021, .024), ("metal", .003, .006),
    ):
        sim.add(rfx.Box((left, .003, .003), (right, .021, .021)), material=name)
    sim.add_thin_conductor(rfx.Box((0., .006, .012), (.024, .018, .012)),
                           sigma_bulk=1000., thickness=1e-5)
    return sim


@pytest.mark.parametrize("name", ["host", "buried", "void", None])
@pytest.mark.parametrize("field,values", [
    ("eps_r", [1., 5.]), ("sigma", [0., 2.]), ("mu_r", [1., 3.]),
])
def test_ordered_writes_then_padding_then_film(name, field, values):
    sim = _layers()
    grid = sim._build_grid()
    base = sim._assemble_materials(grid)[0]
    param = f"{name}.{field}" if name else field
    batch = sweep._build_batched_materials(sim, grid, base, param, jnp.asarray(values))
    targets = (name,) if name else ("host", "twin", "buried", "lossy", "magnetic")
    for i, value in enumerate(values):
        scalar = _layers(targets, **{field: value})._assemble_materials(grid)[0]
        for key in ("eps_r", "sigma", "mu_r"):
            np.testing.assert_array_equal(getattr(batch, key)[i], getattr(scalar, key))
        assert np.any(np.asarray(scalar.sigma_film[0])[0] > 0)
        for actual, expected in zip(batch.sigma_film, scalar.sigma_film, strict=True):
            if expected is None:
                assert actual is None
            else:
                np.testing.assert_array_equal(actual[i], expected)


def _screen(dx, sigma, source=.006):
    sim = rfx.Simulation(domain=(.030, .018, .012), dx=dx, freq_max=12e9, boundary="pec")
    if sigma is not None:
        sim.add_material("screen", eps_r=1., sigma=sigma)
        sim.add(rfx.Box((.012, 0., 0.), (.018, .018, .012)), material="screen")
    sim.add_source((source, .009, .006), "ez", amplitude_kind="field",
                   waveform=rfx.CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.)))
    for x in (.024, .009, .012):
        sim.add_probe((x, .009, .006), "ez")
    return sim


@pytest.mark.parametrize("dx,steps,initial", [(.001, 180, 1e6), (.00075, 232, 5.8e7),
                                             (.0006, 300, 5.8e7)])
def test_pec_crossing_rebuilds_transmission_and_reflection(dx, steps, initial):
    values = [0., 4., 1e6]
    expected = np.stack([_screen(dx, s).run(n_steps=steps).time_series for s in (None, 4., 1e6)])
    j = round(.018 / dx)
    np.testing.assert_allclose(expected[0, j, 0], (.99**2 / 3)**j, rtol=1e-5)
    np.testing.assert_array_equal(expected[2, :, (0, 2)], 0.)
    assert np.any(expected[0, :, 1] != expected[2, :, 1])
    for base in (initial, 0.):
        sim = _screen(dx, base)
        with pytest.warns(UserWarning, match="PEC classification"):
            result = rfx.vmap_material_sweep(sim, "screen.sigma", values, n_steps=steps)
        np.testing.assert_array_equal(result.param_values, values)
        np.testing.assert_array_equal(result.time_series, expected)
        assert sim._resolve_material("screen").sigma == base


def test_only_requested_screen_states_can_block_a_source():
    sim = _screen(.001, 5.8e7, source=.015)
    with pytest.warns(UserWarning, match="PEC classification"):
        result = rfx.vmap_material_sweep(sim, "screen.sigma", [0.], n_steps=24)
    vacuum = _screen(.001, None, source=.015).run(n_steps=24)
    np.testing.assert_array_equal(result.time_series[0], vacuum.time_series)
    with pytest.warns(UserWarning, match="PEC classification"):
        with pytest.raises(ValueError, match="Soft source"):
            rfx.vmap_material_sweep(sim, "screen.sigma", [0., 1e6], n_steps=24)


@pytest.mark.parametrize("param,base,values", [
    ("sigma", .25, [1e6, 2e6]), ("sigma", .25, [1e6 - .01]),
    ("screen.sigma", 1e6, [1e6 - .01]),
])
@pytest.mark.parametrize("monitor", [False, True])
def test_whole_batch_and_float32_pec_boundary(param, base, values, monitor):
    sim = _screen(.001, base)
    if monitor:
        sim.add_flux_monitor(axis="x", coordinate=.021, freqs=jnp.array([9e9]))
    with pytest.warns(UserWarning, match="Falling back to sequential"):
        result = rfx.vmap_material_sweep(sim, param, values, n_steps=24)
    np.testing.assert_array_equal(result.param_values, values)
    for row, sigma in zip(result.time_series, values, strict=True):
        reference = _screen(.001, sigma)
        if monitor:
            reference.add_flux_monitor(axis="x", coordinate=.021, freqs=jnp.array([9e9]))
        scalar = reference.run(n_steps=24)
        np.testing.assert_array_equal(row, scalar.time_series)
        assert bool(np.any(row[:, 2])) == (sigma < 1e6)


def test_same_side_pec_does_not_write_the_background(monkeypatch):
    sim = _cube(.0015, "host", eps_r=2.)
    sim.add(rfx.Box((.003,) * 3, (.006,) * 3), material="pec")
    monkeypatch.setattr(sweep, "_sequential_fallback", _no_fallback)
    values = [1e6, 2e6]
    grid = sim._build_grid()
    base = sim._assemble_materials(grid)[0]
    cells = sweep._build_batched_materials(sim, grid, base, "pec.sigma", jnp.asarray(values))
    np.testing.assert_array_equal(cells.sigma, 0.)
    batch = rfx.vmap_material_sweep(sim, "pec.sigma", values, n_steps=4)
    reference = sim.run(n_steps=4)
    for trace in batch.time_series:
        _check_probes(trace, reference, .0015, 2.)


def test_fallback_targets_survive_a_vacuum_first_member(monkeypatch):
    from types import SimpleNamespace

    sim = _cube(.0015, "ptfe")
    sim.add_material("unused", eps_r=7.)
    sim.add_material("fr4", eps_r=1.)
    sim.add_material("kerr", chi3=1e-18)
    pole = rfx.DebyePole(delta_eps=2., tau=1e-10)
    sim.add_material("polar", debye_poles=[pole])
    for name, left, right in (
        ("air", .003, .006), ("vacuum", .006, .009), ("polar", .009, .012),
        ("fr4", .012, .0135), ("kerr", .015, .018), ("copper", .018, .021),
    ):
        sim.add(rfx.Box((left, .003, .003), (right, .021, .021)), material=name)
    calls = []

    def capture(member, **kwargs):
        calls.append(member)
        return SimpleNamespace(time_series=np.zeros((1, 1)), dt=1., dft_planes=None,
                               settling_db=None, settling_witness=None)

    monkeypatch.setattr(rfx.Simulation, "run", capture)
    values = np.asarray([1., 6.])
    sweep._sequential_fallback(sim, "eps_r", values, n_steps=1)
    for member, value in zip(calls, values, strict=True):
        for name in ("ptfe", "air", "polar", "kerr"):
            assert member._resolve_material(name).eps_r == value
        assert member._resolve_material("kerr").chi3 == 1e-18
        assert member._resolve_material("polar").debye_poles == [pole]
        assert member._resolve_material("unused").eps_r == 7.
        assert member._resolve_material("fr4").eps_r == 1.
        assert member._resolve_material("vacuum").eps_r == 1.
        assert member._resolve_material("copper").eps_r == 1.
    assert set(sim._materials) == {"unused", "fr4", "kerr", "polar"}


def _double_rows(make, name, base, values, steps):
    with pytest.warns(UserWarning, match="Falling back to sequential"):
        result = rfx.vmap_material_sweep(make(base), name, values, n_steps=steps)
    np.testing.assert_array_equal(result.param_values, values)
    assert result.time_series.dtype == np.float64
    for i, value in enumerate(values):
        direct = make(float(value)).run(n_steps=steps)
        np.testing.assert_array_equal(result.time_series[i], direct.time_series)
        assert result.dt[i] == direct.dt
    return result


@pytest.mark.parametrize("dx,field", [(.0015, "eps_r"), (.00075, "sigma"), (.0005, "mu_r")])
def test_graded_double_sweep_resolves_material_derivatives(dx, field):
    with enable_x64():
        domain = (.012,) * 3
        point = (.006,) * 3
        widths = np.full(round(.012 / dx), dx)
        widths[1:3] *= [.95, 1.05]
        props = dict(eps_r=2.5, sigma=1.5, mu_r=1.375)

        def make(value):
            sim = rfx.Simulation(domain=domain, dx=dx, dx_profile=widths, freq_max=12e9,
                                 boundary="pec", precision="float64")
            sim.add_material("host", **{**props, field: value})
            sim.add(rfx.Box((0.,) * 3, domain), material="host")
            sim.add_source(point, "ez", amplitude_kind="current",
                           waveform=rfx.CustomWaveform(lambda t: jnp.where(t == 0., 1e-9, 0.)))
            sim.add_probe(point, "ez")
            sim.add_probe(point, "hx")
            return sim

        delta = 2e-8
        base = props[field]
        result = _double_rows(make, "host." + field, base, base * np.array([1 - delta, 1 + delta]), 16)
        dt = result.dt[0]
        eps = 8.8541878128e-12 * props["eps_r"]
        damping = props["sigma"] * dt / 2
        ez = 1e-9 * dt / (dx**3 * (eps + damping))
        if field == "mu_r":
            samples = result.time_series[:, 1, 1]
            expected = -ez * dt / (dx * 1.25663706212e-6 * base)
        else:
            samples = result.time_series[:, 0, 0]
            expected = -ez * (eps if field == "eps_r" else damping) / (eps + damping)
        np.testing.assert_allclose((samples[1] - samples[0]) / (2 * delta), expected, rtol=1e-5)


def test_port_double_sweep_keeps_the_one_edge_phase_slope():
    with enable_x64():
        dx, resistance, base = .002, 720., 4.25
        dt = .99 * dx / (299792458. * np.sqrt(3))
        eps, mu = 8.8541878128e-12 * base, 1.25663706212e-6
        omega_dt = 2 * np.arcsin(dt / (dx * np.sqrt(eps * mu)))
        z = np.exp(-1j * omega_dt)
        y_cap = eps * (1 - z) / dt
        y = y_cap + (1 + z) / (2 * dx * resistance) + 4 * dt * z / (mu * dx**2 * (1 - z))
        slope = np.imag(-y_cap / y)

        def make(eps_r):
            domain = (.004, .004, .002)
            point = (.002, .002, 0.)
            sim = rfx.Simulation(domain=domain, dx=dx, freq_max=48e9,
                                 boundary="pec", precision="float64")
            sim.add_material("sample", eps_r=eps_r)
            sim.add(rfx.Box((0.,) * 3, domain), material="sample")
            pulse = rfx.ModulatedGaussian(f0=omega_dt / (2 * np.pi * dt), bandwidth=.45, cutoff=5.)
            sim.add_port(point, "ez", waveform=pulse, impedance=resistance)
            sim.add_probe(point, "ez")
            return sim

        delta = np.array([2e-8, 6e-8])
        values = base * (1 + np.outer(delta, [-1., 1.])).ravel()
        result = _double_rows(make, "sample.eps_r", base, values, 1800)
        phase = np.exp(-1j * omega_dt * (np.arange(1800) + 1))
        response = result.time_series[:, :, 0] @ phase
        observed = np.angle(response[1::2] / response[::2]) / (2 * delta)
        np.testing.assert_allclose(observed, slope, rtol=1e-5)


@pytest.mark.parametrize("function", ["parametric", "vmap", "graded"])
def test_a_finished_sweep_keeps_its_own_values(function):
    from rfx import Box, Simulation, parametric_sweep, vmap_material_sweep

    def box(eps):
        profile = np.full(6, .001) if function == "graded" else None
        sim = Simulation(domain=(6e-3,) * 3, dx=1e-3, freq_max=9e9, boundary="pec", dx_profile=profile)
        sim.add_material("filling", eps_r=float(eps))
        sim.add(Box((0, 0, 0), (6e-3,) * 3), material="filling")
        sim.add_source((3e-3,) * 3, "ez")
        sim.add_probe((4e-3, 3e-3, 3e-3), "ez")
        return sim

    expected = [2., 4., 8.00000001] if function == "graded" else [2., 4., 8.]
    values = np.array(expected, np.float64 if function == "graded" else np.float32)
    if function == "parametric":
        result = parametric_sweep(box, "eps", values, n_steps=3)
    elif function == "graded":
        with pytest.warns(UserWarning, match="Falling back to sequential"):
            result = vmap_material_sweep(box(2), "filling.eps_r", values, n_steps=3)
    else:
        result = vmap_material_sweep(box(2), "filling.eps_r", values, n_steps=3)
    values[:] = values[::-1].copy()
    np.testing.assert_array_equal(result.param_values, expected)
