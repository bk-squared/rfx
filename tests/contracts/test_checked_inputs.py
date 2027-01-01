"""Every input the table calls "checked": under a transform it follows the plain call, or the call stops.

``jax.jvp`` must give the plain value and the slope of a central difference, ``jax.jit`` the plain value. An error is
also right; what may not happen is a wrong number without one. Each call passes the named input scaled by a traced 1,
and must work with a plain 1 unless the input takes no number at all (NO_NUMBER).
Most of these tests hold without a repair: they keep a later change from returning a silent zero.
"""

import dataclasses
import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import (
    Box, GaussianPulse, Grid, LorentzPole, Simulation, Sphere, compute_far_field_jax, field_sample_coords,
    make_current_source, make_nonuniform_grid, run_nonuniform, snapshot_axes,
)
from rfx._internal._uniform_specs import SnapshotSpec
from rfx._traced_input_table import DEFAULT_PARAMETERS, ROWS
from rfx.boundaries.depths import FaceDepth
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import MaterialArrays
from rfx.measurement.farfield import NTFFBox, NTFFData
from rfx.measurement.probes import flux_spectrum
from rfx.materials.relative_strength import RelativeStrength
from rfx.model.graded_admission import NominalProfile
from rfx.ringdown import RingdownSpec
from rfx.snapshots import validate_snapshot_spec

MM = 1e-3
SKIP = dict(skip_preflight=True)
CASES = {}


def case(owner, *names):
    def add(call):
        for name in names:
            CASES.setdefault((owner, name), []).append(lambda t, tmp, name=name: call(t, tmp, name))
        return call
    return add


def model(eps=3.0, source=True, **options):
    sim = Simulation(20e9, (12 * MM,) * 3, **{"dx": MM, "boundary": "pec", **options})
    sim.add_material("d", eps_r=eps)
    sim.add(Box((3 * MM,) * 3, (9 * MM, 9 * MM, 6 * MM)), material="d")
    if source:
        sim.add_source((6 * MM, 6 * MM, 8 * MM), "ez", waveform=GaussianPulse(f0=10e9, bandwidth=0.8))
        sim.add_probe((4 * MM, 5 * MM, 7 * MM), "ez")
    return sim


def record(sim, entry="forward", n_steps=60, **options):
    return getattr(sim, entry)(n_steps=n_steps, **SKIP, **options).time_series


@pytest.fixture(scope="module", autouse=True)
def solved():
    CASES_RESULT.append(model().run(n_steps=20, compute_s_params=False, **SKIP))
    yield
    CASES_RESULT.clear()
    PLAIN.clear()


CASES_RESULT = []
PLAIN = {}
"""The untransformed numbers of each call, solved once for both transforms."""
STARTS = dict(n_steps=20, available_memory_gb=8.0, n_steps_for_memory=20, checkpoint_every=5, checkpoint_segments=4,
              n_warmup=2, target_fraction=0.8, safety_factor=1.2, max_levels=2, residual_top_n=3, dpi=60, scale=1000.0,
              figsize=(4.0, 3.0), resolution=MM, cotangents=1)


def scaled(start, t):
    """The start value times ``t``; a choice that is off stays off, as a traced zero."""
    if isinstance(start, tuple):
        return tuple(t * item for item in start)
    if start is False:
        return t - 1
    return t * start if isinstance(start, (int, float)) and start is not True else t


def report_call(owner, function, bound):
    def call(t, tmp, name):
        parameters = inspect.signature(function).parameters
        given = {key: value for key, value in STARTS.items()
                 if key in parameters and parameters[key].default is inspect._empty}
        start = STARTS.get(name, parameters[name].default)
        given[name] = scaled(None if start is inspect._empty else start, t)
        if "path" in parameters:
            given["path"] = str(tmp / "bundle")
        if "filename" in parameters and name != "filename":
            given["filename"] = str(tmp / "shot")
        if "certificate" in owner and name != "compiled":
            given["compiled"] = COMPILED
        if name in ("result", "sim", "state", "extra"):
            given.pop(name)
        if name in ("result", "state"):
            solved = CASES_RESULT[0]
            given[name] = (solved._replace(time_series=t * solved.time_series) if name == "result"
                           else solved.state._replace(ex=t * jnp.ones_like(solved.state.ex)))
        if name == "design_box":
            given[name] = ((3 * MM * t, 3 * MM, 2 * MM), (9 * MM, 9 * MM, 5 * MM))
        if name in ("residual_context", "residual_kwargs"):
            given[name] = {"width": t}
        if name == "extra":
            given[name] = {"design": {"width": t * jnp.ones(3)}}
        if "result" in parameters and parameters["result"].default is inspect._empty and name != "result":
            given["result"] = CASES_RESULT[0]
        if name in ("distributed", "compiled") and given[name] is t:
            given[name] = t - 1
        if name == "check_ad_memory":
            given["n_steps_for_memory"] = 20
        graded = {"dz_profile": np.full(12, MM)} if name in ("n_warmup", "max_levels") else {}
        sim = model(3.0 * t if name == "sim" else 3.0, **graded)
        return getattr(sim, function.__name__)(**given) if bound else function(sim, **given)
    return call


COMPILED = jax.jit(lambda x: x).lower(1.0).compile()
for _owner, _names in DEFAULT_PARAMETERS.items():
    case(_owner, *_names)(report_call(_owner, getattr(Simulation, _owner.split(".")[1]), True))
for _owner, _name, _state, _ in ROWS:
    if _state == "checked" and _owner in ("Simulation.artifact_report", "Simulation.export_artifact_bundle"):
        case(_owner, _name)(report_call(_owner, getattr(Simulation, _owner.split(".")[1]), True))
    elif _state == "checked" and "." not in _owner and _owner[0].islower():
        case(_owner, _name)(report_call(_owner, getattr(rfx, _owner), False))


@case("Simulation.__init__", "dx", "dt_min_cell")
def _(t, tmp, name):
    if name == "dx":
        return record(model(dx=MM * t))
    return model(dt=1e-12, dt_min_cell=MM * t, dz_profile=np.full(12, MM)).freeze_mesh().dt


@case("Simulation.__init__", "boundary")
@case("BoundarySpec", "x", "y", "z")
@case("Boundary", "conformal")
def _(t, tmp, name):
    traced = Boundary("pec", "pec", conformal=t > 0.5)
    axes = {axis: traced if name in (axis, "boundary", "conformal") else "pec" for axis in "xyz"}
    return record(model(boundary=BoundarySpec(**axes)))


@case("Simulation.__init__", "nominal_profiles")
@case("NominalProfile", "cells", "traced_cells")
def _(t, tmp, name):
    widths = np.full(12, MM)
    profile = NominalProfile(cells=widths * (1.0 if name == "traced_cells" else t),
                             traced_cells=(3 * t, 6 * t) if name == "traced_cells" else (3, 6))
    return jax.jit(lambda moved: record(model(dz_profile=moved, nominal_profiles={"z": profile}, dt=1.2e-12,
                                              dt_min_cell=0.7 * MM)))(jnp.asarray(widths))


@case("Simulation.add", "shape")
def _(t, tmp, name):
    sim = model(1.5)
    sim.add(Sphere((6 * MM,) * 3, 2.7 * MM * t), material="d")
    return record(sim)


@case("Simulation.add_coaxial_port", "terminates")
def _(t, tmp, name):
    sim = Simulation(20e9, (12 * MM,) * 3, dx=0.5 * MM)
    sim.add_coaxial_port((6 * MM,) * 3, face="top", terminates=t)
    return sim.freeze_mesh().dt


@case("Simulation.add_port", "terminates")
def _(t, tmp, name):
    sim = model()
    sim.add_port((5 * MM, 5 * MM, 8 * MM), "ez", impedance=50.0, terminates=t)
    return record(sim, n_steps=30)


@case("Simulation.add_msl_port", "terminates", "waveform")
def _(t, tmp, name):
    sim = Simulation(20e9, (20 * MM, 12 * MM, 8 * MM), dx=0.5 * MM, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("sub", eps_r=3.0)
    sim.add(Box((0, 0, 0), (20 * MM, 12 * MM, MM)), material="sub")
    sim.add(Box((6 * MM, 5 * MM, MM), (20 * MM, 7 * MM, MM)), material="pec")
    drive = dict(terminates=t) if name == "terminates" else dict(waveform=GaussianPulse(f0=10e9 * t, bandwidth=0.8))
    sim.add_msl_port((6 * MM, 6 * MM, 0.0), width=2 * MM, height=MM, direction="+x", impedance=50.0, **drive)
    sim.add_probe((12 * MM, 6 * MM, 0.5 * MM), "ez")
    return record(sim)


@case("Simulation.add_floquet_port", "freqs")
def _(t, tmp, name):
    sim = Simulation(20e9, (12 * MM,) * 3, dx=MM, boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    sim.add_floquet_port(3 * MM, axis="z", freqs=t * jnp.array([9e9, 10e9]))
    sim.add_probe((6 * MM,) * 3, "ex")
    return sim.run(n_steps=30, compute_s_params=False, **SKIP).time_series


@case("Simulation.add_refinement", "z_range", "xy_margin", "tau")
def _(t, tmp, name):
    value = {"z_range": (4 * MM * t, 8 * MM), "xy_margin": 2 * MM * t, "tau": 0.5 * t}[name]
    sim = model()
    sim.add_refinement(**{"z_range": (4 * MM, 8 * MM), "ratio": 2, "validation": "research", name: value})
    return record(sim, "run", 10, compute_s_params=False)


@case("Simulation.compute_coaxial_two_port", "extra_flux_monitors")
@case("Simulation.compute_coax_msl_transition", "extra_flux_monitors")
def _(t, tmp, name):
    """Both calls end in this reader; the monitors of a traced list have traced accumulators."""
    planes = {key: t * jnp.ones((2, 3, 3), jnp.complex64) for key in ("e1_dft", "e2_dft", "h1_dft", "h2_dft")}
    return flux_spectrum(SimpleNamespace(**planes, dA=MM**2, dA2=None), exact_f64=True)


@case("Simulation.compute_waveguide_s_matrix", "port_reference_sims")
def _(t, tmp, name):
    def guide(eps=None):
        sim = Simulation(10e9, (0.12, 0.04, 0.02), boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=10,
                         dx=0.004)
        if eps is not None:
            sim.add_material("f", eps_r=eps)
            sim.add(Box((0.05, 0, 0), (0.07, 0.04, 0.02)), material="f")
        for x, direction in ((0.01, "+x"), (0.11, "-x")):
            sim.add_waveguide_port(x, direction=direction, name=direction, mode=(1, 0), mode_type="TE", f0=6e9,
                                   freqs=jnp.linspace(4.5e9, 8e9, 3), ref_offset=3, probe_offset=8, n_modes=1)
        return sim
    return guide().compute_waveguide_s_matrix(n_steps=200, normalize="flux", **SKIP,
                                              port_reference_sims=[guide(1.5 * t), guide()]).s_params


@case("Simulation.conductor_mask", "grid", "sigma_threshold")
def _(t, tmp, name):
    if name == "sigma_threshold":
        return model().conductor_mask(GRID, sigma_threshold=1e6 * t)
    return model().conductor_mask(GRID._replace(dt=GRID.dt * t))


@case("Simulation.forward", "pinned_sheet_layout")
def _(t, tmp, name):
    sim = Simulation(15e9, (20 * MM, 20 * MM, 16 * MM), dx=MM, dz_profile=np.full(16, MM), boundary="cpml",
                     cpml_layers=6)
    sim.add_pinned_sheet(plane_index=6, i_range=(6, 14), j_range=(6, 14), name="patch")
    sim.add_source((10 * MM,) * 3, "ex")
    sim.add_probe((8 * MM, 8 * MM, 9 * MM), "ex")
    return record(sim, pinned_sheet_layout=((t * jnp.ones((8, 9)), t * jnp.ones((9, 8))),))


@case("Simulation.forward", "ringdown", "snapshot")
@case("Simulation.run", "ringdown", "snapshot")
def _(t, tmp, name):
    options = {"ringdown": t} if name == "ringdown" else {"snapshot": SnapshotSpec(interval=10 * t, components=("ez",))}
    return [record(model(), entry, **options) for entry in ("forward", "run")]


@case("RingdownSpec", "identification_probes", "probe_freqs", "probe_normalization")
def _(t, tmp, name):
    spec = {"identification_probes": (((8 * MM, 7 * MM, 3 * MM), "ez"),), "probe_freqs": (12e9, 13e9)}
    spec[name] = {"identification_probes": (((8 * MM * t, 7 * MM, 3 * MM), "ez"),), "probe_freqs": (12e9 * t, 13e9),
                  "probe_normalization": t}[name]
    sim = Simulation(20e9, (12 * MM, 11 * MM, 5 * MM), dx=MM, boundary="pec")
    sim.add_material("fill", eps_r=2.2, sigma=5e-3)
    sim.add(Box((0, 0, 0), (12 * MM, 11 * MM, 5 * MM)), material="fill")
    sim.add_source((2 * MM, 2 * MM, MM), "ez", waveform=GaussianPulse(f0=13e9, bandwidth=0.8))
    sim.add_probe((8 * MM, 7 * MM, 3 * MM), "ez")
    return record(sim, n_steps=600, ringdown=RingdownSpec(**spec))


@case("Simulation.shard_distributed_override", "array", "pad_value")
def _(t, tmp, name):
    array, pad = np.ones((13,) * 3), 1.0
    return jnp.sum(model().shard_distributed_override(t * jnp.asarray(array) if name == "array" else array,
                                                      pad_value=t * pad if name == "pad_value" else pad))


@case("MeshShape", "mesh", "validate")
def _(t, tmp, name):
    trimesh = pytest.importorskip("trimesh")
    corners = MM * np.array([[3.0, 3, 3], [9, 3, 3], [3, 9, 3], [3, 3, 9]])
    mesh = trimesh.Trimesh(vertices=corners, faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], process=False)
    if name == "mesh":
        mesh.vertices = corners * t
    shape = rfx.MeshShape(mesh, **({"validate": t} if name == "validate" else {}))
    return shape.mask(Grid(20e9, (12 * MM,) * 3, dx=MM))


@case("RelativeStrength", "reference", "value")
def _(t, tmp, name):
    strength = RelativeStrength(3.6e21 * t, 1.0) if name == "reference" else RelativeStrength(3.6e21, t)
    sim = model()
    sim.add_material("p", eps_r=2.0, lorentz_poles=[LorentzPole(omega_0=6e10, delta=1e10, kappa=strength)])
    sim.add(Box((3 * MM, 3 * MM, 6 * MM), (9 * MM, 9 * MM, 8 * MM)), material="p")
    return [record(sim), record(sim, "run", compute_s_params=False)]


@case("SnapshotSpec", *SnapshotSpec._fields)
def _(t, tmp, name):
    spec = SnapshotSpec(interval=10, components=("ez",), slice_axis=2, slice_index=6)
    value = (t,) if name == "components" else t * (getattr(spec, name) or 0)
    spec = spec._replace(**{name: value})
    validate_snapshot_spec(spec, 40)
    return snapshot_axes(Grid(20e9, (12 * MM,) * 3, dx=MM), spec, 40)["ez"].times_s


@case("Grid", "dx", "boundary_depths")
def _(t, tmp, name):
    if name == "dx":
        return Grid(20e9, (12 * MM,) * 3, dx=MM * t).dt
    faces = tuple(FaceDepth(face.name, face.kind, face.declared * t, face.realized)
                  for face in Grid(20e9, (12 * MM,) * 3, dx=MM).boundary_depths)
    return Grid(20e9, (12 * MM,) * 3, dx=MM, boundary_depths=faces).dt


WIDTHS = np.array([1.0, 1.0, 1.0, 0.9, 0.8, 0.65, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0]) * MM
GRID = make_nonuniform_grid((10 * MM, 10 * MM), WIDTHS, MM, 3)
BLOCK = Box((2 * MM, 2 * MM, 3 * MM), (6 * MM, 6 * MM, 5 * MM))
SURFACE = NTFFBox(4, 12, 4, 12, 4, 14, jnp.array([8e9]), face_centre=True)
FACES = [jnp.asarray(np.random.default_rng(seed).normal(size=(1, *size, 4, 2)) @ [1, 1j], jnp.complex64)
         for seed, size in enumerate(((8, 10),) * 4 + ((8, 8),) * 2)]


def far_field(grid):
    field = compute_far_field_jax(NTFFData(*FACES), SURFACE, grid, jnp.array([0.4, 1.2]), jnp.array([0.3]))
    return jnp.abs(field.E_theta) ** 2 + jnp.abs(field.E_phi) ** 2


def grid_record(grid):
    air = MaterialArrays(jnp.ones(GRID.shape), jnp.zeros(GRID.shape), jnp.ones(GRID.shape))
    source = make_current_source(grid, (6, 6, 7), "ez", lambda now: jnp.exp(-(((now - 40e-12) / 12e-12) ** 2)), 60, air)
    return run_nonuniform(grid, air, 60, sources=[source], probes=[(10, 9, 10, "ez")])["time_series"]


READERS = (far_field, grid_record, BLOCK.mask, lambda grid: field_sample_coords(grid, "ez")["z"],
           lambda grid: snapshot_axes(grid, SnapshotSpec(interval=10, components=("ez",)), 60)["ez"].times_s)


def moved_grid(name, t):
    """One field scaled. The exact copy of a width goes with its width, as a caller must keep the two together."""
    if name == "domain":
        value = tuple(t * length for length in (10 * MM, 10 * MM, float(WIDTHS.sum())))
    elif name == "boundary_depths":
        value = tuple(FaceDepth(f.name, f.kind, f.declared * t, f.realized) for f in GRID.boundary_depths)
    elif name in ("nominal_cells", "traced_cells"):
        value = {"z": t * jnp.ones(2)}
    elif isinstance(getattr(GRID, name), dict):
        value = {key: item * t for key, item in getattr(GRID, name).items()}
    else:
        old = getattr(GRID, name)
        value = t * (old if isinstance(old, (int, float)) else jnp.asarray(old))
    exact = {"dx_arr": "dx_arr_f64", "dy_arr": "dy_arr_f64", "dz": "dz_f64"}.get(name)
    return GRID._replace(**{name: value}, **({exact: None} if exact else {}))


GRID_FIELDS = [name for owner, name, state, _ in ROWS if owner == "NonUniformGrid" and state == "checked"]
for _read in READERS:
    case("NonUniformGrid", *GRID_FIELDS)(
        lambda t, tmp, name, read=_read: read(moved_grid(name, t)))


STEPS = {"nx", "ny", "nz", "cpml_layers", "face_layers", "pad_x_lo", "pad_x_hi", "pad_y_lo", "pad_y_hi", "pad_z_lo",
         "pad_z_hi", "slice_axis", "slice_index", "start_step", "interval", "distributed", "compiled", "strict",
         "subpixel_smoothing"}
"""Whole numbers and choices: their slope is zero, and a small step has no meaning."""
SUMMARY = {"result", "extra", "sim", "n_steps"}
"""A report writes a description in place of a traced number given here."""
NO_NUMBER = {"design", "checkpoint", "residual_fun", "artifact_root", "sparameter_calculator", "calculator",
             "execution", "devices", "graph", "terminates", "ringdown", "probe_normalization", "components"}


def numbers(value, path="", depth=8):
    """The numbers in a result by their path, also inside reports."""
    if hasattr(value, "to_dict") and not is_tracer(value):
        value = value.to_dict()
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        items = zip(value._fields, value)
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        items = vars(value).items()
    else:
        kinds = (int, float, complex, np.ndarray, np.generic, jax.Array)
        number = isinstance(value, kinds) and not isinstance(value, bool)
        return {path: jnp.asarray(value)} if number and getattr(value, "dtype", np.dtype(float)).kind != "O" else {}
    return {key: item for name, part in items if depth
            for key, item in numbers(part, f"{path}/{name}", depth - 1).items()}


def near(got, plain):
    got, plain = np.asarray(got), np.asarray(plain)
    size = np.max(np.abs(plain), initial=0) if plain.dtype != bool else 0
    return got.shape == plain.shape and np.allclose(got, plain, rtol=2e-5, atol=2e-5 * size, equal_nan=True)


@pytest.mark.parametrize("transform", ["jvp", "jit"])
@pytest.mark.parametrize("owner, name", list(CASES), ids=lambda part: part)
def test_a_checked_input_follows_or_stops(owner, name, transform, tmp_path):
    for call in CASES[owner, name]:
        def read(t):
            return numbers(call(t, tmp_path))

        if call not in PLAIN:
            try:
                PLAIN[call] = read(1)
            except Exception:
                assert name in NO_NUMBER, "the call must work without a transform"
                PLAIN[call] = None
        plain = PLAIN[call]
        try:
            got, slope = jax.jvp(read, (1.0,), (1.0,)) if transform == "jvp" else (jax.jit(read)(1.0), {})
            jax.effects_barrier()
        except Exception:
            continue
        assert plain is not None
        assert name in SUMMARY or set(got) == set(plain)
        shared = set(got) & set(plain)
        for path in shared:
            assert near(got[path], plain[path]), path
        slopes = {path: np.asarray(slope[path]) for path in shared & set(slope)
                  if slope[path].dtype != jax.dtypes.float0}
        if name in STEPS:
            assert not any(map(np.any, slopes.values())), "a step or a choice has no derivative"
            continue
        wrong = set(slopes)
        for step in (3e-3, 3e-2):
            if wrong:
                high, low = read(1 + step), read(1 - step)
                for path in list(wrong):
                    difference = (np.asarray(high[path], complex) - np.asarray(low[path], complex)) / (2 * step)
                    bar = 0.02 * np.max(np.abs(difference), initial=0) + 3e-4 * np.max(np.abs(plain[path]), initial=0)
                    if np.max(np.abs(slopes[path] - difference), initial=0) <= bar:
                        wrong.discard(path)
        assert not wrong


def test_every_checked_row_has_a_call():
    rows = {(owner, part) for owner, name, state, _ in ROWS if state == "checked"
            for part in (DEFAULT_PARAMETERS[owner] if name == "*" else (name,))}
    explicit = {(owner, name) for owner, name, state, _ in ROWS if name != "*" and state != "checked"}
    assert rows - explicit <= set(CASES)
