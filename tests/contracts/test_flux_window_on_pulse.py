"""A Hann or Tukey flux monitor weighs a pulse by its arrival; the run says so, and only then."""

import warnings

import numpy as np
import pytest

from rfx import CWSource, GaussianPulse, Simulation, flux_spectrum

MM = 1e-3
CODE = "flux.window_on_pulse"
PULSE = GaussianPulse(f0=5e9, bandwidth=0.8)
CW = CWSource(f0=5e9, ramp_steps=5)


def _scene(mesh, windows, *drives, alpha=0.25, plane_wave=False):
    options = dict(freq_max=10e9, dx=MM, cpml_layers=8,
                   boundary=dict(x="periodic", y="periodic", z="cpml"))
    if mesh == "uniform":
        sim = Simulation(domain=(3 * MM, 3 * MM, 90 * MM), **options)
    else:
        dz = 1 - 0.3 * np.sin(np.pi * (np.arange(104) + 0.5) / 104) ** 2
        sim = Simulation(domain=(3 * MM, 3 * MM, 0.0), dz_profile=dz * 90 * MM / dz.sum(), **options)
    for index, waveform in enumerate(drives):
        for i in range(3):
            for j in range(3):
                sim.add_source((i * MM, j * MM, (10 + index) * MM), "ex", waveform=waveform,
                               amplitude_kind="current")
    for window in windows:
        for z, name in ((25, "near"), (75, "far")):
            sim.add_flux_monitor(axis="z", coordinate=z * MM, freqs=np.array([5e9]),
                                 name=f"{window} {name}", dft_window=window, dft_window_alpha=alpha)
    return sim


@pytest.mark.parametrize("window", ["hann", "tukey"])
def test_a_window_reads_the_same_on_both_meshes(window):
    """Equal cells declared as a uniform and as a graded mesh are one drawing; the pulse passes early in the record."""
    flux = []
    for profile in (None, np.full(90, MM)):
        sim = Simulation(freq_max=10e9, dx=MM, cpml_layers=8, boundary=dict(x="periodic", y="periodic", z="cpml"),
                         domain=(3 * MM, 3 * MM, 90 * MM if profile is None else 0.0), dz_profile=profile)
        for i in range(3):
            for j in range(3):
                sim.add_source((i * MM, j * MM, 10 * MM), "ex", waveform=PULSE, amplitude_kind="current")
        sim.add_flux_monitor(axis="z", coordinate=25 * MM, freqs=np.array([4e9, 5e9, 6e9]), name="near",
                             dft_window=window)
        result = _run(sim, "run")[0]
        flux.append((float(result.grid.dt), np.asarray(flux_spectrum(result.flux_monitors["near"]))))
    (dt, uniform), (dt_graded, graded) = flux
    assert dt == pytest.approx(dt_graded, rel=1e-6)
    np.testing.assert_allclose(uniform, graded, rtol=1e-3)


def _run(sim, entry, n_steps=1200):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        result = getattr(sim, entry)(n_steps=n_steps)
    told = [str(w.message) for w in said if "flux monitor window on a pulse" in str(w.message)]
    return result, told, [d for d in result.diagnostics if d.code == CODE]


def _ratio(result, window):
    near, far = (float(flux_spectrum(result.flux_monitors[f"{window} {name}"])[0]) for name in ("near", "far"))
    return far / near


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
def test_a_window_on_a_pulse_is_named(mesh, entry):
    result, told, found = _run(_scene(mesh, ("rect", "hann", "tukey"), PULSE), entry)
    assert abs(_ratio(result, "rect") - 1) < 0.01
    assert abs(_ratio(result, "hann") - 1) > 0.5
    assert abs(_ratio(result, "tukey") - 1) > 0.005
    assert len(told) == 1
    assert "'hann near' (hann)" in told[0] and "'tukey far' (tukey)" in told[0] and "rect near" not in told[0]
    assert [d.subject for d in found] == ["hann near", "hann far", "tukey near", "tukey far"]
    assert all(0 < d.values["drive_end_step"] < d.values["n_steps"] == 1200 for d in found)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
def test_a_drive_still_on_and_a_flat_window_stay_silent(mesh, entry):
    for sim in (_scene(mesh, ("hann", "tukey"), CW), _scene(mesh, ("rect",), PULSE),
                _scene(mesh, ("tukey",), PULSE, alpha=0.0)):
        _, told, found = _run(sim, entry, 400)
        assert not told and not found


def test_a_pulse_beside_a_continuous_wave_is_named():
    _, told, found = _run(_scene("uniform", ("hann",), PULSE, CW), "run")
    assert len(told) == 1 and len(found) == 2


def test_a_plane_wave_pulse_is_named():
    sim = Simulation(domain=(30 * MM,) * 3, freq_max=10e9, dx=1.5 * MM, cpml_layers=6)
    sim.add_tfsf_source(f0=5e9, bandwidth=0.8)
    sim.add_flux_monitor(axis="x", coordinate=15 * MM, freqs=np.array([5e9]), dft_window="hann", name="plane")
    _, told, found = _run(sim, "run", 600)
    assert len(told) == 1 and [d.subject for d in found] == ["plane"]


def test_low_level_loops_weigh_a_plane_and_refuse_a_window_without_a_length():
    """``run`` weighs a DFT plane as its flux monitor does; the early stop has no length to weigh with."""
    from rfx.grid import Grid
    from rfx.core.yee import init_materials
    from rfx.measurement.probes import init_dft_plane_probe
    from rfx.simulation import make_source, run, run_until_decay

    grid = Grid(freq_max=10e9, domain=(12 * MM,) * 3, dx=MM, cpml_layers=0)
    materials, steps = init_materials(grid.shape), 60
    source = make_source(grid, (6 * MM,) * 3, "ez", PULSE, steps)

    def plane(window):
        return init_dft_plane_probe(axis=2, index=4, component="ez", freqs=np.array([5e9]), grid_shape=grid.shape,
                                    dft_total_steps=steps, dft_window=window)

    done = run(grid, materials, steps, boundary="pec", sources=[source], dft_planes=[plane("hann"), plane("rect")])
    hann, rect = (np.asarray(p.accumulator) for p in done.dft_planes)
    assert np.abs(hann - rect).max() > 0.05 * np.abs(rect).max()

    def without_length(window, count=0):
        return init_dft_plane_probe(axis=2, index=4, component="ez", freqs=np.array([5e9]), grid_shape=grid.shape,
                                    dft_total_steps=count, dft_window=window)

    found = run(grid, materials, steps, boundary="pec", sources=[source], dft_planes=[without_length("hann")])
    np.testing.assert_array_equal(np.asarray(found.dft_planes[0].accumulator), hann)
    with pytest.raises(ValueError, match="made for dft_total_steps=40"):
        run(grid, materials, steps, boundary="pec", sources=[source], dft_planes=[without_length("hann", 40)])
    with pytest.raises(ValueError, match="dft_window must be"):
        without_length("boxcar")
    with pytest.raises(ValueError, match="needs the number of steps"):
        run_until_decay(grid, materials, boundary="pec", sources=[source], dft_planes=[plane("hann")], max_steps=steps)


def test_the_graded_low_level_loop_weighs_a_plane_over_its_own_steps():
    from rfx import make_nonuniform_grid, run_nonuniform
    from rfx.core.yee import init_materials
    from rfx.measurement.probes import init_dft_plane_probe
    from rfx.stepping.graded_loop import run_nonuniform_until_decay

    grid = make_nonuniform_grid((12 * MM, 12 * MM), np.full(12, MM), MM, cpml_layers=0)
    materials, steps = init_materials(grid.shape), 60
    source = (6, 6, 6, "ez", np.asarray([float(PULSE(n * grid.dt)) for n in range(steps)], np.float32))

    def plane(window, count=0):
        return init_dft_plane_probe(axis=2, index=4, component="ez", freqs=np.array([5e9]), grid_shape=grid.shape,
                                    dft_total_steps=count, dft_window=window)

    done = run_nonuniform(grid, materials, steps, sources=[source],
                          dft_planes=[plane("hann"), plane("hann", steps), plane("rect")])
    hann, given, rect = (np.asarray(p.accumulator) for p in done["dft_planes"])
    np.testing.assert_array_equal(hann, given)
    assert np.abs(hann - rect).max() > 0.05 * np.abs(rect).max()
    with pytest.raises(ValueError, match="made for dft_total_steps=40"):
        run_nonuniform(grid, materials, steps, sources=[source], dft_planes=[plane("hann", 40)])
    with pytest.raises(ValueError, match="needs the number of steps"):
        run_nonuniform_until_decay(grid, materials, sources=[source], dft_planes=[plane("hann", steps)], max_steps=steps)
