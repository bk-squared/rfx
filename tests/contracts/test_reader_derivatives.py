"""Every number a solve returns has the derivative of its value, or is listed here as value only.

The scene is solved once with a tangent on one design variable and again at displaced values.
Each numeric field of the result is then compared with the difference of its own values, so a
reader that cuts, bends or loses the derivative fails without being named in a test.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, RfxUnsupported, Simulation, SnapshotSpec
from rfx.api import ForwardResult, Result
from rfx.model import NominalProfile
from tests._multi_device_scene import host_devices

MM = 1e-3
STEPS = 300
FREQS = np.asarray([6e9, 9e9])
STEP = 2e-5
BAR = 1e-4

VALUE_ONLY = {
    "settling_db": "a report on the record length",
    "settling_witness": "a report on the record length",
    "settling_echo_bound": "a bound the settling report reads",
    "ntff_data.c_": "the rounding remainder of the running sums",
    "current_moment_data.1": "the rounding remainder of the running sums",
}
NOT_IN_SCENE = {
    "grid": "the mesh",
    "ntff_box": "the declared surface",
    "current_moment_monitor": "the declared slab",
    "realized_geometry": "a report on the solved structure",
    "diagnostics": "messages",
    "tfsf_angle_deg": "a declaration",
    "design_box_held_edges": "a count",
    "sheet_reports_skipped": "a count",
    "settling_probe_info": "a report on the record length",
    "source_end_index": "a step number",
    "settling_source_end_index": "a step number",
    "settling_accumulator_end_index": "a step number",
    "settling_probe_source_end_index": "a step number",
    "settling_coverage": "a report on the record length",
    "sparam_read_ids": "names",
    "coax_port_metadata": "a coaxial port",
    "waveguide_ports": "a waveguide port",
    "waveguide_sparams": "a waveguide port",
    "waveguide_port_flux": "a waveguide port",
    "wire_port_sparams": "the wire port rows",
    "ringdown": "a completed record",
    "adjoint_settling": "the adjoint gradient",
    "drive_fields": "one record per drive",
}


def solve(entry, *, graded=False, wire=False, moment=False, scattering=False,
          amplitude=1.3, eps_r=2.2, sigma=.02, shift=None, devices=None):
    profile = {}
    if graded:
        widths = np.ones(16) * MM
        widths[9:11] = .9 * MM, 1.1 * MM
        profile = dict(dx_profile=widths)
    if shift is not None:
        nominal = np.ones(16) * MM
        widths = jnp.asarray(nominal).at[7].add(shift * MM).at[8].add(-shift * MM)
        profile = dict(dx_profile=widths, dt=1.5e-12)
        if isinstance(shift, jax.core.Tracer):
            profile.update(dt_min_cell=.8 * MM,
                           nominal_profiles={"x": NominalProfile(nominal, (7, 9))})
        else:
            profile.update(dx_profile=np.asarray(widths))
    sim = Simulation(domain=(16 * MM, 12 * MM, 12 * MM), dx=MM, freq_max=15e9,
                     boundary="cpml", cpml_layers=2, precision="float32" if devices else "float64", **profile)
    sim.add_material("fill", eps_r=eps_r, sigma=sigma)
    sim.add(Box((6 * MM, 4 * MM, 4 * MM), (12 * MM, 8 * MM, 6 * MM)), material="fill")
    sim.add_port((5 * MM, 6 * MM, 5 * MM), "ez", impedance=50., extent=2 * MM if wire else None,
                 waveform=GaussianPulse(f0=8e9, bandwidth=1., amplitude=amplitude))
    sim.add_probe((11 * MM, 6 * MM, 5 * MM), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=10 * MM, component="ez",
                            freqs=jnp.asarray(FREQS), name="cut")
    sim._time_recorded_dft_planes = {"cut"}
    if shift is None:
        sim.add_flux_monitor(axis="x", coordinate=11 * MM, freqs=jnp.asarray(FREQS), name="flux")
    sim.add_ntff_box((3 * MM,) * 3, (13 * MM, 9 * MM, 9 * MM), freqs=FREQS)
    if devices is None:
        sim.add_energy_windows("window", [(100, 200, None)])
    if moment:
        sim.add_current_moment_monitor(
            (3 * MM, 2 * MM, 3 * MM), (13 * MM, 10 * MM, 7 * MM), 2 * MM, FREQS)
    options = dict(n_steps=STEPS, skip_preflight=True, snapshot=SnapshotSpec(
        interval=50, components=("ez",), slice_axis=2, slice_index=7))
    if entry == "run":
        return sim.run(compute_s_params=scattering, devices=devices, **options)
    return sim.forward(port_s11_freqs=jnp.asarray(FREQS), **options)


def numbers(value, path, found):
    if isinstance(value, (jax.Array, np.ndarray, np.inexact, float, complex)):
        if jnp.issubdtype(jnp.result_type(value), jnp.inexact):
            found[path] = jnp.asarray(value)
        return
    if hasattr(value, "_fields"):
        parts = [(name, getattr(value, name)) for name in value._fields]
    elif hasattr(value, "__dataclass_fields__"):
        parts = [(name, getattr(value, name)) for name in value.__dataclass_fields__]
    elif isinstance(value, dict):
        parts = value.items()
    elif isinstance(value, (tuple, list)):
        parts = enumerate(value)
    else:
        return
    for name, part in parts:
        numbers(part, f"{path}.{name}", found)


def names(result):
    return getattr(result, "_fields", None) or tuple(result.__dataclass_fields__)


def read(result, value_only=VALUE_ONLY):
    found = {}
    for name in names(result):
        if name not in NOT_IN_SCENE or name == "wire_port_sparams":
            numbers(getattr(result, name), name, found)
    return {path: value for path, value in found.items()
            if not path.startswith(tuple(value_only))}


def wrong_readers(solve_at, point, *, one_sided, read=read, h=None, single=()):
    """Numbers named in ``single`` are formed in single precision whatever their dtype."""
    h = h or STEP * (abs(point) or .02)
    values, slopes = jax.jvp(lambda t: read(solve_at(t)), (jnp.asarray(point),), (jnp.asarray(1.),))
    ahead = read(solve_at(point + h))
    if one_sided:
        plain, far = read(solve_at(point)), read(solve_at(point + 2 * h))
        difference = {k: (4 * ahead[k] - far[k] - 3 * plain[k]) / (2 * h) for k in ahead}
    else:
        behind = read(solve_at(point - h))
        difference = {k: (ahead[k] - behind[k]) / (2 * h) for k in ahead}
    assert set(values) == set(ahead)
    wrong, moving = {}, set()
    for path, expected in difference.items():
        peak = float(jnp.max(jnp.abs(expected), initial=0.))
        rounding = (1e-6 if path in single else 1e-14) * float(jnp.max(jnp.abs(values[path]), initial=0.)) / h
        error = float(jnp.max(jnp.abs(slopes[path] - expected), initial=0.))
        if peak > 100 * rounding:
            moving.add(path)
        if not error <= BAR * peak + rounding:
            wrong[path] = dict(difference=peak, error=error)
    return wrong, moving


ROWS = {
    "forward-uniform-permittivity": ("forward", "eps_r", 2.2, {}),
    "forward-graded-conductivity": ("forward", "sigma", .02, dict(graded=True, wire=True)),
    "forward-uniform-amplitude": ("forward", "amplitude", 1.3, dict(moment=True)),
    "run-uniform-conductivity": ("run", "sigma", .02, dict(wire=True)),
    "run-graded-permittivity": ("run", "eps_r", 2.2, dict(graded=True)),
    "forward-graded-background-material": ("forward", "eps_r", 1., dict(graded=True)),
    "run-uniform-background-material": ("run", "eps_r", 1., dict(wire=True)),
    "forward-uniform-lossless-material": ("forward", "sigma", 0., dict(wire=True)),
    "run-graded-lossless-material": ("run", "sigma", 0., dict(graded=True)),
    "forward-cell-width": ("forward", "shift", .05, {}),
    "forward-cell-width-wire": ("forward", "shift", 0., dict(wire=True)),
}
ALWAYS_MOVING = {"time_series", "dft_planes.cut.accumulator", "dft_time_records.cut",
                 "sparam_time_records.0.samples", "energy_windows.window.stored",
                 "flux_monitors.flux.e1_dft", "ntff_data.x_hi"}


@pytest.mark.parametrize("row", ROWS)
def test_every_number_has_the_derivative_of_its_value(row):
    entry, variable, point, options = ROWS[row]
    with jax.enable_x64():
        wrong, moving = wrong_readers(
            lambda t: solve(entry, **{variable: t}, **options), point,
            one_sided=point in (0., 1.) and variable != "shift")
    assert not wrong
    expected = {path for path in ALWAYS_MOVING if variable != "shift" or "flux" not in path}
    assert expected <= moving, expected - moving


@pytest.mark.parametrize("entry,kind", [("forward", ForwardResult), ("run", Result)])
def test_every_result_field_is_read_or_listed(entry, kind):
    with jax.enable_x64():
        result = solve(entry, moment=True, scattering=True)
    assert type(result) is kind
    found = {}
    for name in kind._fields:
        numbers(getattr(result, name), name, found)
    seen = {path.split(".")[0] for path in found}
    unlisted = set(kind._fields) - seen - set(NOT_IN_SCENE) - set(VALUE_ONLY)
    assert not unlisted, f"add {sorted(unlisted)} to the scene, or say why it has no derivative"


@pytest.mark.parametrize("entry", ["forward", "run"])
def test_current_moments_refuse_a_traced_material_by_name(entry):
    with jax.enable_x64(), pytest.raises(RfxUnsupported, match="traced eps_r of a declared material"):
        jax.jvp(lambda e: solve(entry, moment=True, eps_r=e).time_series, (2.2,), (1.,))


def test_run_refuses_the_derivative_of_its_scattering_matrix_by_name():
    with jax.enable_x64(), pytest.raises(NotImplementedError, match="port_s11_freqs"):
        jax.jvp(lambda e: solve("run", scattering=True, eps_r=e).time_series, (2.2,), (1.,))


@pytest.mark.distributed
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("variable,point", [("amplitude", 1.3), ("eps_r", 2.2)],
                         ids=["amplitude", "permittivity"])
def test_two_devices_give_the_derivative_of_one(variable, point, graded):
    """The rows above check one device; both sides here are in single precision."""
    pair = host_devices(2)

    def slopes(devices):
        return jax.jvp(lambda t: read(solve("run", graded=graded, devices=devices, **{variable: t})),
                       (point,), (1.,))[1]

    one, two = slopes(pair[:1]), slopes(pair)
    assert set(one) == set(two)
    assert {"time_series", "sparam_time_records.0.samples", "dft_time_records.cut"} <= set(one)
    for path in one:
        family = [k for k in one if k.split(".")[0] == path.split(".")[0] and k[-2:-1] == path[-2:-1]]
        peak = max(float(jnp.max(jnp.abs(one[k]), initial=0.)) for k in family)
        error = float(jnp.max(jnp.abs(two[path] - one[path]), initial=0.))
        assert error <= BAR * peak, (path, error, peak)
        if path in ("time_series", "sparam_time_records.0.samples", "dft_time_records.cut"):
            assert peak > 0, path
