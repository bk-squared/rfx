"""The distributed time loop owns slabs, never whole-domain setup buffers.

Measure in a fresh process so arrays retained by unrelated tests cannot satisfy
(or violate) the live-array invariant. No distributed runtime is started: the
root conftest supplies two virtual CPU devices.
An earlier measurement using ``_setup_census`` in fresh two-device processes found only material inputs at
whole-domain x extent.
"""

from rfx.geometry.rasterize_grid import unpadded_high_walls

from functools import partial
import inspect
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from types import FunctionType, SimpleNamespace

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, SingleDeviceSharding
import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation
from rfx.core.yee import EPS_0, MaterialArrays
from rfx.materials.debye import DebyeCoeffs
from rfx.materials.lorentz import LorentzCoeffs, lorentz_pole
from rfx.runners import distributed_nu, distributed_v2
from rfx.stepping import slab_wrap
from rfx.runners import _distributed_common as common
from rfx.runners._distributed_common import shard_stacked, shard_x_slabs, split_array_x

pytestmark = pytest.mark.distributed

_DISPERSION_CASES = ("debye", "debye2", "lorentz", "mixed", "pad_debye", "cpml_lorentz")


def _dispersion_kinds(case):
    return (("debye", "lorentz") if case == "mixed" else
            ("debye",) if case in ("debye", "debye2", "pad_debye") else
            ("lorentz",) if case in ("lorentz", "cpml_lorentz") else ())


def _build_box(case):
    """In the lossy case, ``eps_r`` and ``sigma`` vary in space, so a compiler cannot reduce them to scalars."""
    sim = Simulation(
        freq_max=15e9,
        domain=((16 if case == "pad_debye" else 14 if case == "pad" else 15) * 1e-3,
                7e-3, 7e-3), dx=1e-3,
        boundary="cpml" if case in ("cpml", "cpml_lorentz") else "pec",
        cpml_layers=2 if case in ("cpml", "cpml_lorentz") else 0,
        dz_profile=np.array([0.8, 1.2, 0.9, 1.1, 1.0, 0.8, 1.2]) * 1e-3
        if case == "nu" else None,
    )
    if case == "volume":
        sim.add(Box((5e-3, 2e-3, 2e-3), (7e-3, 3e-3, 5e-3)), material="pec")
    elif case == "lossy":
        sim.add_material("lossy", eps_r=4.4, sigma=0.02)
        sim.add(Box((5e-3, 2e-3, 2e-3), (10e-3, 6e-3, 6e-3)), material="lossy")
    elif case in _DISPERSION_CASES:
        poles = {}
        if "debye" in _dispersion_kinds(case):
            poles["debye_poles"] = [DebyePole(delta_eps=1.0, tau=1e-11)]
            if case == "debye2":
                poles["debye_poles"].append(DebyePole(delta_eps=0.5, tau=3e-11))
        if "lorentz" in _dispersion_kinds(case):
            poles["lorentz_poles"] = [lorentz_pole(
                delta_eps=1.0, omega_0=2 * np.pi * 3e9, delta=1e9)]
        sim.add_material("dispersive", eps_r=4.0, **poles)
        sim.add(Box((5e-3, 2e-3, 2e-3), (10e-3, 6e-3, 6e-3)), material="dispersive")
        if case == "mixed":
            sim.add(Box((5e-3, 2e-3, 2e-3), (7e-3, 3e-3, 5e-3)), material="pec")
            sim.add_material("lossy", eps_r=4.4, sigma=0.02)
            sim.add(Box((10e-3, 2e-3, 2e-3), (13e-3, 6e-3, 6e-3)), material="lossy")
    sim.add_source((8e-3, 4e-3, 4e-3), "ez", amplitude_kind="field")
    sim.add_probe((6e-3, 4e-3, 4e-3), "ez")
    return sim


_SETUP_CASES = ('pec', 'cpml', 'debye', 'lorentz', 'mixed', 'lumped')
_SETUP_POINTS = ['stage_dispersion_debye_return', 'stage_dispersion_lorentz_return',
                 'realize_materials_return', 'split_entry', 'prepare_end']


_SETUP_BASE_ROLES = {
    'pec': ['materials.eps_r', 'materials.sigma', 'materials.mu_r'],
    'cpml': ['materials.eps_r', 'materials.sigma', 'materials.mu_r'],
    'debye': ['materials.eps_r', 'materials.sigma', 'materials.mu_r', 'debye_spec.1.0'],
    'lorentz': ['materials.eps_r', 'materials.sigma', 'materials.mu_r', 'lorentz_spec.1.0'],
    'mixed': ['materials.eps_r', 'materials.sigma', 'materials.mu_r',
              'debye_spec.1.0', 'lorentz_spec.1.0', 'pec_mask',
              'pec_edges.0', 'pec_edges.1', 'pec_edges.2'],
    'lumped': ['materials.eps_r', 'materials.sigma', 'materials.mu_r',
               'materials.sigma_lumped.2'],
}


@pytest.mark.parametrize('case', _SETUP_CASES)
def test_setup_whole_arrays_are_base_material_inputs(case):
    from collections import Counter
    env = {**os.environ, 'JAX_PLATFORMS': 'cpu',
           'XLA_FLAGS': '--xla_force_host_platform_device_count=2',
           'PYTHONPATH': str(Path(__file__).resolve().parents[3])}
    run = subprocess.run(
        [sys.executable, '-W', 'ignore', str(Path(__file__).resolve()), 'setup', case],
        env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    records = [json.loads(line.removeprefix('SETUP_CENSUS '))
               for line in run.stdout.splitlines() if line.startswith('SETUP_CENSUS ')]
    assert len(records) == 1, run.stdout
    assert [s['point'] for s in records[0]['samples']] == _SETUP_POINTS
    for sample in records[0]['samples']:
        whole = [a for a in sample['arrays'] if a['whole']]
        actual = Counter(a['role'] for a in whole)
        assert actual <= Counter(_SETUP_BASE_ROLES[case]), (sample['point'], whole)
        assert sample['arrays'], 'the observer must sample live setup arrays'


def _setup_census(frame, nx):
    """Describe every live array without retaining device buffers in the record."""
    roles = {}

    def visit(value, path):
        if isinstance(value, jax.Array):
            roles.setdefault(id(value), path)
        elif hasattr(value, '_fields'):
            for name, child in zip(value._fields, value):
                visit(child, path + '.' + name)
        elif isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                visit(child, path + '.' + str(index))
        elif isinstance(value, dict):
            for name, child in value.items():
                visit(child, path + '.' + str(name))

    frames = []
    while frame is not None:
        frames.append(frame)
        frame = frame.f_back
    for name in ('materials', 'pec_edges', 'pec_mask', 'debye_spec', 'lorentz_spec'):
        for frame in frames:
            if name in frame.f_locals:
                visit(frame.f_locals[name], name)
    for frame in frames:
        for name in ('carry', 'inputs', 'invariants', 'local_materials', 'inverse', 'loss'):
            if name in frame.f_locals:
                visit(frame.f_locals[name], name)
    records = []
    for value in jax.live_arrays():
        shape = tuple(value.shape)
        whole = len(shape) >= 3 and shape[-3] == nx
        records.append(dict(role=roles.get(id(value), 'unclassified'), shape=shape,
                            dtype=str(value.dtype), devices=len(value.devices()), whole=whole))
    return records


def _measure_setup(case, *, base=False):
    if case == 'lumped':
        from tests.unit.runners.test_distributed_lumped_port_s import _model
        sim = _model()
    else:
        sim = _build_box(case)
    nx = sim._build_grid().shape[0]
    samples = []

    class SetupObserved(Exception):
        pass

    def profile(frame, event, value):
        module = frame.f_globals.get('__name__')
        name = frame.f_code.co_name
        if base and event == 'call' and name == 'cut' and module == 'rfx.stepping.slab':
            caller = frame.f_back
            if caller.f_globals.get('__name__') == 'rfx.runners.distributed_v2':
                samples.append(dict(point='base_pre_cut', arrays=_setup_census(caller, nx)))
                raise SetupObserved
        elif not base:
            if (event == 'return' and module == 'rfx.stepping.slab_setup'
                    and name in ('realize_materials', 'stage_dispersion')
                    and frame.f_locals.get('uniform')
                    and frame.f_back.f_code.co_name == 'prepare_uniform'
                    and frame.f_back.f_globals.get('__name__') == 'rfx.stepping.slab_wrap_uniform'):
                producer = name + ('_' + frame.f_locals['family'] if name == 'stage_dispersion' else '')
                samples.append(dict(point=producer + '_return', arrays=_setup_census(frame, nx)))
            elif event == 'call' and name == 'split' and module == 'rfx.stepping.slab_wrap':
                samples.append(dict(point='split_entry', arrays=_setup_census(frame, nx)))
            elif event == 'return' and name == 'prepare_uniform' and module == 'rfx.stepping.slab_wrap_uniform':
                samples.append(dict(point='prepare_end', arrays=_setup_census(frame, nx)))
                raise SetupObserved

    sys.setprofile(profile)
    try:
        sim.run(n_steps=3, devices=jax.devices('cpu')[:2], skip_preflight=True,
                compute_s_params=False)
    except SetupObserved:
        pass
    finally:
        sys.setprofile(None)
    assert [s['point'] for s in samples] == (['base_pre_cut'] if base else _SETUP_POINTS)
    print('SETUP_CENSUS ' + json.dumps(dict(case=case, samples=samples)))


def _measure(case, multi_process):
    if case in ("msl", "msl_graded"):
        from tests.unit.runners._msl_multidevice_scene import build_scene
        sim = build_scene("T1_graded" if case == "msl_graded" else "T1").sim
    else:
        sim = _build_box(case)
    graded = case in ("nu", "msl_graded")
    devices = jax.devices("cpu")[:2]
    assert len(devices) == 2
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    cells = int(np.prod(grid.shape))
    records = []
    runner = distributed_nu if graded else distributed_v2
    scan = slab_wrap.step_scan
    boundary_ghosts_true = None
    hlo_constants = []
    hlo_constants_parsed = []
    slab_cells = cells // len(devices)
    nx_local = (grid.shape[0] + (-grid.shape[0]) % len(devices)) // len(devices) + 2
    init_extents = {kind: [] for kind in _dispersion_kinds(case)}
    ghost_checks = []

    from rfx.materials.debye import init_debye as _init_debye
    from rfx.materials.lorentz import init_lorentz as _init_lorentz
    init_codes = {_init_debye.__code__: "debye", _init_lorentz.__code__: "lorentz",
                  common.debye_pole_coeffs.__code__: "debye",
                  common.lorentz_pole_coeffs.__code__: "lorentz"}

    def profile_init(frame, event, arg):
        if event == "call" and frame.f_code in init_codes:
            if "shape" in frame.f_locals:
                init_extents[init_codes[frame.f_code]].append(int(frame.f_locals["shape"][0]))
            materials = frame.f_locals.get("materials")
            if materials is not None:
                init_extents.setdefault(init_codes[frame.f_code], []).append(
                    int(materials.eps_r.shape[0]))

    sys.setprofile(profile_init)

    def traced_jit(f, *args, **kwargs):
        entry = jax.jit(f, *args, **kwargs)

        def run(*entry_args, **entry_kwargs):
            nonlocal boundary_ghosts_true
            bound = inspect.signature(f).bind(*entry_args, **entry_kwargs).arguments
            mask = bound['invariants'].get('pec_edge_masks')
            if mask is not None:
                masks = mask if isinstance(mask, tuple) else (mask,)
                boundary_ghosts_true = 0
                for component in masks:
                    slabs = np.asarray(component).reshape(len(devices), -1, *component.shape[1:])
                    boundary_ghosts_true += int(slabs[0, 0].sum() + slabs[-1, -1].sum())
            hlo = entry.lower(*entry_args, **entry_kwargs).compile().as_text()
            matches = list(re.finditer(
                r"(\w+)\[([\d,]*)\](?:\{[^}]*\})?\s+constant\(", hlo))
            hlo_constants_parsed.append(len(matches))
            for match in matches:
                dims = [int(d) for d in match.group(2).split(",") if d]
                if dims and int(np.prod(dims)) >= slab_cells:
                    hlo_constants.append((match.group(1), dims))
            result = entry(*entry_args, **entry_kwargs)
            for kind in _dispersion_kinds(case):
                coeffs = bound['invariants'][kind + '_coeffs']
                assert all(value is not None for value in (coeffs.loss, coeffs.cb, coeffs.cc))
                eps0 = np.float32(EPS_0)
                vacuum = {"relax": np.float32(1.0), "cb": np.float32(grid.dt) / eps0,
                          "cc": np.float32(1.0) / eps0,
                          "damping": np.float32(1.0), "restoring": np.float32(1.0)}
                for name, field in zip(coeffs._fields, coeffs):
                    if name == "box":
                        continue
                    pad = np.float32(vacuum.get(name, 0.0))
                    for arr in jax.tree_util.tree_leaves(field):
                        extent, held = (nx_local, *grid.shape[1:]), (True, True)
                        if coeffs.box is not None and arr.shape[-3:] == coeffs.box.shape:
                            extent, (lo, hi) = coeffs.box.shape, coeffs.box.bounds[0]
                            held = (lo == 0, hi == nx_local)
                        slabs = np.asarray(arr).reshape(len(devices), -1, *extent)
                        ends = (slabs[0, :, 0], slabs[-1, :, -1])
                        for row in (end for end, inside in zip(ends, held) if inside):
                            expected = np.full_like(row, pad)
                            assert np.array_equal(row, expected), (kind, name, "physical ghost pad")
                            assert row.tobytes() == expected.tobytes(), (kind, name, "ghost bits")
                    ghost_checks.append(kind + "." + name)
            return result

        return run

    def traced_scan(body, carry, *args, **kwargs):
        sys.setprofile(None)
        captured = []
        seen = set()

        def walk(value, path):
            if isinstance(value, jax.core.Tracer) or id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, jax.Array):
                if value.ndim >= 3:
                    captured.append((path, value.shape, value.nbytes))
                return
            if isinstance(value, FunctionType):
                for name, cell in zip(value.__code__.co_freevars, value.__closure__ or ()):
                    try:
                        child = cell.cell_contents
                    except ValueError:
                        continue
                    walk(child, f"{path}.{name}")
            if isinstance(value, (tuple, list)):
                for name, child in zip(getattr(value, "_fields", range(len(value))), value):
                    walk(child, f"{path}[{name}]")
            if isinstance(value, partial):
                walk(value.func, f"{path}.func")
                walk(value.args, f"{path}.args")
                for name, child in (value.keywords or {}).items():
                    walk(child, f"{path}.keywords[{name}]")
            if hasattr(value, "__wrapped__"):
                walk(value.__wrapped__, f"{path}.__wrapped__")

        walk(body, "scan")
        per_device = {str(d): 0 for d in devices}
        whole = []
        for arr in jax.live_arrays():
            for shard in arr.addressable_shards:
                per_device[str(shard.device)] += shard.data.nbytes
                split = (not arr.sharding.is_fully_replicated
                         and len(arr.sharding.device_set) > 1)
                spatial = (int(np.prod(shard.data.shape[-3:])) if shard.data.ndim >= 3
                           else shard.data.size)
                if (spatial if split else shard.data.size) >= cells:
                    whole.append((str(shard.device), arr.shape, str(arr.dtype),
                                  type(arr.sharding).__name__))
        invariants = body.keywords['invariants']
        placeholder_shapes = {}
        for material in ('debye', 'lorentz'):
            if material in _dispersion_kinds(case):
                continue
            assert carry.get(material) is None
            assert invariants.get(material + '_coeffs') is None
        records.append({"whole": whole, "bytes": per_device, "placeholders": placeholder_shapes,
                        "captured": captured, "hlo_constants": hlo_constants,
                        "hlo_constants_parsed": hlo_constants_parsed,
                        "init_extents": init_extents, "nx_local": nx_local,
                        "ghost_checks": ghost_checks,
                        "pec_mask_boundary_ghosts_true": boundary_ghosts_true})
        return scan(body, carry, *args, **kwargs)

    if graded:
        slab_wrap.run_steps.__kwdefaults__["scan_loop"] = traced_scan
    else:
        original_run = slab_wrap.run_steps

        def observed_run(*args, **kwargs):
            return original_run(*args, **kwargs, compile_loop=traced_jit, scan_loop=traced_scan)

        slab_wrap.run_steps = observed_run
    runner_jax = SimpleNamespace(**{**vars(jax), "jit": traced_jit})
    if multi_process:
        runner_jax.process_index = lambda: 1
    runner.jax = runner_jax
    result = sim.run(n_steps=3, devices=devices)
    jax.block_until_ready(result.time_series)
    assert records, "the memory gate must observe the time-stepping scan"
    print("MEMORY_STAGING " + json.dumps(records))


@pytest.mark.parametrize("case,multi_process", [
    ("pec", False), ("cpml", False), ("pad", False), ("volume", False),
    ("nu", False), ("debye", False), ("debye2", False), ("lorentz", False),
    ("lossy", False), ("pec", True), ("cpml", True), ("volume", True), ("lossy", True),
    ("mixed", False), ("pad_debye", False), ("cpml_lorentz", False),
    ("msl", False), ("msl_graded", False),
    *((case, True) for case in _DISPERSION_CASES),
])
def test_time_loop_holds_only_local_slabs(case, multi_process):
    """The shared slab convention needs only its existing halo."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu",
           "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
           "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    run = subprocess.run(
        [sys.executable, "-W", "ignore", str(Path(__file__).resolve()), case, str(int(multi_process))],
        env=env, text=True, capture_output=True, timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    records = [json.loads(line.removeprefix("MEMORY_STAGING "))
               for line in run.stdout.splitlines() if line.startswith("MEMORY_STAGING ")]
    assert len(records) == 1, run.stdout
    for record in records[0]:
        assert not record["captured"], f"per-cell scan captures: {record['captured']}"
        assert record["hlo_constants_parsed"] and min(record["hlo_constants_parsed"]) > 0, (
            "no HLO constant parsed: the literal check would pass vacuously")
        assert not record["hlo_constants"], (
            f"per-cell literals compiled into the scan: {record['hlo_constants']}")
        assert not record["whole"], f"whole-domain single-device arrays: {record['whole']}"
        sizes = list(record["bytes"].values())
        assert len(sizes) == 2 and min(sizes) > 0
        assert max(sizes) <= 1.25 * min(sizes), f"unbalanced device bytes: {record['bytes']}"
        shapes = record["placeholders"]
        kinds = _dispersion_kinds(case)
        assert not shapes
        for name, shape in shapes.items():
            assert np.prod(shape) <= 2, f"per-cell placeholder {name}: {shape}"
        for kind in kinds:
            extents = record["init_extents"][kind]
            assert extents and max(extents) <= record["nx_local"], (
                f"whole-domain {kind} initialization: {extents}; nx_local={record['nx_local']}")
        assert len(record["ghost_checks"]) == (5 if "debye" in kinds else 0) + (6 if "lorentz" in kinds else 0)
        if case in ("volume", "mixed"):
            assert record["pec_mask_boundary_ghosts_true"] == 0, (
                "PEC mask physical-boundary ghost rows must be False (#931): "
                f"{record['pec_mask_boundary_ghosts_true']} True cells")


@pytest.mark.parametrize("nx", [8, 7])
@pytest.mark.parametrize("kind,pad_value", [("eps_r", 1.0), ("sigma", 0.0), ("mu_r", 1.0), ("pec", False)])
def test_direct_slabs_are_bit_identical(nx, kind, pad_value):
    devices = jax.devices("cpu")[:2]
    if len(devices) < 2:
        pytest.skip("requires two virtual CPU devices")
    sharding = NamedSharding(Mesh(np.array(devices), ("x",)), P("x"))
    rng = np.random.default_rng(1053)
    values = rng.standard_normal((nx, 3, 4)).astype(np.float32)
    if kind == "pec":
        values = values > 0
    arr = jnp.asarray(values)
    pad_x = nx % 2
    if pad_x:
        arr = jnp.pad(arr, ((0, pad_x), (0, 0), (0, 0)),
                      constant_values=True if kind == "pec" else pad_value)
    expected = shard_stacked(split_array_x(arr, 2, 1, pad_value), sharding)
    actual = shard_x_slabs(arr, 2, (nx + pad_x) // 2, 1, pad_value, sharding)
    assert actual.dtype == expected.dtype
    for got, want in zip(actual.addressable_shards, expected.addressable_shards):
        assert got.device == want.device and got.index == want.index
        assert np.array_equal(np.asarray(got.data), np.asarray(want.data))


_MANY_DEVICE_SLABS = """
import itertools, numpy as np, jax, jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from rfx.runners._distributed_common import shard_stacked, shard_x_slabs, split_array_x
devices = jax.devices("cpu")
assert len(devices) == 4, devices
rng = np.random.default_rng(931)
checked = 0
for n, nx, (kind, pad_value) in itertools.product(
        (3, 4), (8, 9, 10, 11, 13),
        (("eps_r", 1.0), ("sigma", 0.0), ("pec", False))):
    mesh_devices = devices[:n][::-1] if nx % 2 else devices[:n]  # also a permuted mesh order
    sharding = NamedSharding(Mesh(np.array(mesh_devices), ("x",)), P("x"))
    values = rng.standard_normal((nx, 3, 4)).astype(np.float32)
    if kind == "pec":
        values = values > 0
    pad_x = (-nx) % n
    arr = jnp.asarray(values)
    if pad_x:
        arr = jnp.pad(arr, ((0, pad_x), (0, 0), (0, 0)),
                      constant_values=True if kind == "pec" else pad_value)
    nx_per = (nx + pad_x) // n
    expected = shard_stacked(split_array_x(arr, n, 1, pad_value), sharding)
    actual = shard_x_slabs(arr, n, nx_per, 1, pad_value, sharding)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    for got, want in zip(actual.addressable_shards, expected.addressable_shards):
        assert got.device == want.device and got.index == want.index
        assert np.array_equal(np.asarray(got.data), np.asarray(want.data)), (n, nx, kind)
    checked += 1
print("MANY_DEVICE_SLABS_OK", checked)
"""


def test_direct_slabs_bit_identical_on_three_and_four_devices():
    """Interior ranks (a slab with neighbours on both sides) exist only with 3+ devices."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu",
           "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
           "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", _MANY_DEVICE_SLABS],
                         env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "MANY_DEVICE_SLABS_OK 30" in run.stdout, run.stdout

def test_direct_slabs_callback_only_builds_addressable_shards(monkeypatch):
    """Emulate rank 1's callback index; fail if rank 0 is staged as well.
    The callback stub omits ``dtype`` to match JAX 0.4.33's ``make_array_from_callback`` signature."""
    values = jnp.arange(8 * 3 * 4, dtype=jnp.float32).reshape(8, 3, 4)
    seen = []
    reads = []

    class ReadRecorder:
        shape = values.shape
        ndim = values.ndim
        dtype = values.dtype

        def __getitem__(self, index):
            reads.append(index)
            return values[index]

    def local_callback(shape, sharding, callback):
        assert shape == (12, 3, 4)
        index = (slice(6, 12), slice(None), slice(None))
        result = callback(index)
        seen.append(np.asarray(result))
        return result

    monkeypatch.setattr(jax, "make_array_from_callback", local_callback)
    mesh = Mesh(np.array(jax.devices()[:2]), ("x",))
    shard_x_slabs(ReadRecorder(), 2, 4, 1, 0.0, NamedSharding(mesh, P("x")))
    assert len(seen) == 1
    assert reads == [slice(3, 8)]
    expected = np.pad(np.asarray(values)[3:8], ((0, 1), (0, 0), (0, 0)))
    assert np.array_equal(seen[0], expected)


def _bits(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype, label
    assert np.isfinite(a).all() and np.isfinite(b).all(), label + " nonfinite"
    assert a.tobytes() == b.tobytes(), (label, int(np.count_nonzero(a != b)))


def _within_rounding(a, b, label):
    """At most 9 spacings of the largest value: the two sides form E coefficients in different compiled programs."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype, label
    assert np.isfinite(a).all() and np.isfinite(b).all(), label + " nonfinite"
    difference = np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))
    gate = 9 * np.spacing(np.float32(np.max(np.abs(b))))
    assert difference <= gate, (label, float(difference), float(gate))


def _completed_slabs(staged, materials, sg, dt, mesh):
    """Finish the E coefficients on each slab from its edge means, as the setup of a run does."""
    coeffs, state = staged
    assert coeffs.ca is coeffs.cb is coeffs.cc is None, "the staging leaves the E coefficients to the slab's materials"

    @partial(shard_map, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"), check_vma=False)
    def complete(c, m):
        rank = jax.lax.axis_index("x")
        means = common.slab_e_component_materials(m, sg.nx_per_rank, sg.nx, rank,
                                                  cell_sizes=common.slab_cell_sizes(sg, rank), high_wall=(False, False, False))
        return common.slab_dispersion_coeffs(c, means, dt, sg.nx_per_rank, sg.nx, rank)

    return jax.jit(complete)(coeffs, materials), state


def _check_slabs(actual, expected, sg):
    """Owned cells follow the whole-domain coefficients; physical ghosts and alignment pads their fill.

    E coefficients can differ by rounding. Pole terms and carries are exact. A ghost row between two slabs
    takes the value of its own cell, so it is not compared.
    """
    checked = 0
    a_leaves = jax.tree_util.tree_flatten_with_path(actual)[0]
    b_leaves = jax.tree_util.tree_flatten_with_path(expected)[0]
    assert len(a_leaves) == len(b_leaves)
    for (path, a), (_, b) in zip(a_leaves, b_leaves):
        label = str(path)
        for x, y in zip(a.addressable_shards, b.addressable_shards):
            assert x.device == y.device and x.index == y.index
            xa, ya = np.asarray(x.data), np.asarray(y.data)
            rank = (x.index[0].start or 0) // xa.shape[0]
            nx_owned = min(sg.nx_per_rank, sg.nx - rank * sg.nx_per_rank)
            if path[0].idx == 1 and actual[1].box is not None:
                assert actual[1].box == expected[1].box
                _bits(xa, ya, label + " whole local polarization")
                checked += 1
                continue
            sl = (slice(1, 1 + nx_owned), slice(None), slice(None))
            if xa.ndim == 4:
                sl = (slice(None),) + sl
            is_e = any(f"name='{n}'" in label for n in ("loss", "cb", "cc"))
            (_within_rounding if is_e else _bits)(xa[sl], ya[sl], label)
            rows = rank * sg.nx_per_rank - 1 + np.arange(sg.nx_local)
            physical = (rows < 0) | (rows >= sg.nx)
            if np.any(physical):
                pad = (slice(None), physical) if xa.ndim == 4 else physical
                _bits(xa[pad], ya[pad], label + " physical pad")
            checked += 1
    return checked


def _direct_dispersion_slabs():
    """Owned coefficients, fixed pole terms and physical pads on uneven meshes."""
    import itertools
    from rfx.materials.debye import init_debye
    from rfx.materials.lorentz import init_lorentz
    from rfx.runners import distributed_nu as nu

    devices = jax.devices("cpu")
    assert len(devices) == 4
    rng = np.random.default_rng(1208)
    checked = 0
    for n, pad, poles in itertools.product((2, 3, 4), (0, 1), (1, 2)):
        nx = n * 4 - pad
        shape = (nx, 3, 4)
        mesh_devices = devices[:n][::-1] if pad else devices[:n]
        mesh = Mesh(np.array(mesh_devices), ("x",))
        shd = NamedSharding(mesh, P("x"))
        dt = np.float64(1e-12)
        sg = SimpleNamespace(n_devices=n, ghost_width=1, pad_x=pad, nx=nx,
                             nx_padded=n * 4, nx_per_rank=4, nx_local=6, ny=3, nz=4,
                             dt=dt, e_cell_sizes=(None, None, None))
        materials = MaterialArrays(
            eps_r=jnp.asarray(rng.uniform(1, 6, shape).astype(np.float32)),
            sigma=jnp.asarray(rng.uniform(0, 0.1, shape).astype(np.float32)),
            mu_r=jnp.ones(shape, dtype=jnp.float32))
        masks = [jnp.asarray(rng.random(shape) > 0.5) for _ in range(poles)]
        padded, padded_masks = materials, masks
        if pad:
            widths = ((0, pad), (0, 0), (0, 0))
            padded = MaterialArrays(*(jnp.pad(a, widths, constant_values=v)
                                      for a, v in zip(materials[:3], (1., 0., 1.))))
            padded_masks = [jnp.pad(m, widths, constant_values=False) for m in masks]
        debye = ([DebyePole(1.0, 1e-11), DebyePole(0.5, 3e-11)][:poles], padded_masks)
        lorentz = ([lorentz_pole(1.0, 2 * np.pi * 3e9, 1e9),
                    lorentz_pole(0.5, 2 * np.pi * 5e9, 2e9)][:poles], padded_masks)
        actual = common.stage_dispersion_slabs(padded, dt, debye, lorentz, n, 4, 1, shd, nx=nx, high_wall=(False, False, False))
        placed = MaterialArrays(*(shard_x_slabs(a, n, 4, 1, v, shd)
                                  for a, v in zip(padded[:3], (1., 0., 1.))))
        for spec, init, split_c, split_s, got in zip(
                (debye, lorentz), (init_debye, init_lorentz),
                (nu.shard_debye_coeffs_x_slab, nu.shard_lorentz_coeffs_x_slab),
                (nu.shard_debye_state_x_slab, nu.shard_lorentz_state_x_slab), actual):
            coeffs, state = init(spec[0], materials, dt, mask=masks, high_wall=(False,) * 3)
            expected = split_c(coeffs, sg, mesh), split_s(state, sg, mesh)
            got = _completed_slabs(got, placed, sg, dt, mesh)
            checked += _check_slabs(got, expected, sg)
    print("DISPERSION_SLABS_OK", checked)


def _addressable_dispersion_slabs():
    """A remote rank stages only its own pole-mask halo before shard_map."""
    devices = jax.devices("cpu")[:2]
    mesh = Mesh(np.array(devices), ("x",))
    local_only = NamedSharding(mesh, P("x"))
    values = jnp.arange(8 * 3 * 4, dtype=jnp.float32).reshape(8, 3, 4) + 1
    materials = MaterialArrays(values, values * 0.001, jnp.ones_like(values))
    mask = values > 10
    reads, constructions = [], []

    class MaskRecorder:
        is_fully_addressable = False
        shape = mask.shape
        ndim = mask.ndim
        dtype = mask.dtype

        def __getitem__(self, index):
            reads.append(index)
            return mask[index]

    def local_callback(shape, sharding, callback):
        assert shape == (12, 3, 4) and sharding is local_only
        return jax.device_put(callback((slice(6, 12), slice(None), slice(None))), devices[1])

    def pole_setup(poles, masks, dt, kind, got_mesh, nx_per, nx, shape, **kw):
        assert got_mesh is mesh and (nx_per, nx, shape) == (4, 8, (12, 3, 4))
        assert masks[0].devices() == {devices[1]}
        expected = np.pad(np.asarray(mask[3:8]), ((0, 1), (0, 0), (0, 0)))
        assert np.array_equal(np.asarray(masks[0]), expected)
        constructions.append(kind)
        return None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jax, "make_array_from_callback", local_callback)
        patch.setattr(common, "stage_slab_pole_coeffs", pole_setup)
        common.stage_dispersion_slabs(
            materials, np.float64(1e-12), ([DebyePole(1., 1e-11)], [MaskRecorder()]),
            ([lorentz_pole(1., 2 * np.pi * 3e9, 1e9)], [MaskRecorder()]),
            2, 4, 1, local_only, nx=8, high_wall=(False, False, False))
    assert reads == [slice(3, 8), slice(3, 8)]
    assert constructions == ["debye", "lorentz"]
    print("ADDRESSABLE_DISPERSION_OK")


@pytest.mark.parametrize("mode,marker", [
    ("direct_dispersion", "DISPERSION_SLABS_OK 1296"),
    ("addressable_dispersion", "ADDRESSABLE_DISPERSION_OK"),
])
def test_dispersion_slabs_in_subprocess(mode, marker):
    """The 1296 checks count 36 coefficient/state arrays x (2 + 3 + 4) devices x 2 pads x 2 pole counts."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu",
           "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
           "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    run = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).resolve()), mode],
                         env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    assert marker in run.stdout, run.stdout


def _buffer_key(value):
    return tuple((shard.device.id, shard.data.unsafe_buffer_pointer())
                 for shard in value.addressable_shards)


def _byte_equal(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _peak_pin(mode):
    import weakref
    from rfx.stepping import slab_setup as setup
    from rfx.stepping import slab_wrap_uniform as uniform
    from rfx.stepping.slab import Slab, pole_fill, material_kind, cut
    from rfx.stepping.slab_view import product_rows
    mesh = Mesh(np.asarray(jax.devices('cpu')[:2]), ('x',))
    layout = Slab(15, 2)
    publish = setup._publish_materials

    def entries(products, host):
        staged, inverse, loss = products
        records = []
        for path, value in jax.tree_util.tree_flatten_with_path(staged)[0]:
            if hasattr(value, 'ndim') and value.ndim >= (3 if host else 4):
                records.append((value, material_kind(path)))
        records.extend((a, 'eps_r') for a in jax.tree.leaves(inverse))
        if loss is not None:
            for tree, kind in zip(loss, ('eps_r', 'sigma')):
                records.extend((a, kind) for a in jax.tree.leaves(tree))
        return records

    if mode in ('T1', 'T2'):
        references, pairs = [], []

        def owned():
            shape = (2, layout.nx_local + 1, 3, 4)
            a = jax.device_put(jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape),
                               NamedSharding(mesh, P('x')))
            b = a + 2
            products = [MaterialArrays(a, b, a), (a, a), ((a, a), (b, b))]
            references.extend((weakref.ref(a), weakref.ref(b)))
            pairs.extend((_buffer_key(value), pole_fill(kind)) for value, kind in entries(products, False))
            return products

        calls = []
        def observed(value, *args, **kwargs):
            if not references:
                return product_rows(value, *args, **kwargs)
            if calls and value is not references[calls[-1]]():
                assert references[calls[-1]]() is None, 'T1 previous group input is alive'
            calls.append(next(i for i, ref in enumerate(references) if ref() is value))
            return product_rows(value, *args, **kwargs)

        if mode == 'T1':
            class TailObserved(Exception):
                pass

            def record(products):
                for value, _ in entries(products, False):
                    if all(ref() is not value for ref in references):
                        references.append(weakref.ref(value))

            def checked(products, layout, mesh, device):
                assert device is None
                record(products)
                publish(products, layout, mesh, device)
                assert all(ref() is None for ref in references)
                raise TailObserved

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(setup, '_publish_materials', checked)
                patch.setattr(setup, 'product_rows', observed)
                try:
                    _build_box('cpml_lorentz').run(n_steps=3, devices=jax.devices('cpu')[:2],
                        skip_preflight=True, compute_s_params=False)
                except TailObserved:
                    pass
            assert calls and len(calls) == len(references)
        else:
            result = publish(owned(), layout, mesh, None)
            assert len({_buffer_key(a) for a in jax.tree.leaves(result)}) == len(set(pairs)), 'T2 duplicate output buffers'
    elif mode == 'T4b':
        shape = (2, layout.nx_local + 1, 3, 4)
        value = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
        result = publish([MaterialArrays(value, value, None), None, None], layout, mesh, None)[0]
        assert _buffer_key(result.eps_r) != _buffer_key(result.sigma), 'T4b fills were merged'
        _byte_equal(result.eps_r, product_rows(value, layout, mesh, 'eps_r'))
        _byte_equal(result.sigma, product_rows(value, layout, mesh, 'sigma'))
    else:
        seen = []
        class Observed(Exception):
            pass

        if mode.startswith('T4'):
            def checked(products, layout, mesh, device):
                staged, inverse, loss = products
                def per_path(path, a):
                    if not hasattr(a, 'ndim') or a.ndim < (3 if device is not None else 4):
                        return a
                    return per_leaf(a, material_kind(path))
                def per_leaf(a, kind):
                    return (cut(a, layout, kind, mesh=mesh) if device is not None else
                            product_rows(a, layout, mesh, kind))
                expected = (jax.tree_util.tree_map_with_path(per_path, staged),
                            jax.tree.map(lambda a: per_leaf(a, 'eps_r'), inverse),
                            None if loss is None else tuple(jax.tree.map(
                                lambda a: per_leaf(a, kind), tree)
                                for tree, kind in zip(loss, ('eps_r', 'sigma'))))
                del staged, inverse, loss
                result = publish(products, layout, mesh, device)
                assert jax.tree.structure(result) == jax.tree.structure(expected)
                for actual, reference in zip(jax.tree.leaves(result), jax.tree.leaves(expected)):
                    _byte_equal(actual, reference)
                seen.append(device is not None)
                raise Observed
        references = []
        original_input = setup.input_materials
        def input_checked(cells, *args, **kwargs):
            if mode == 'T3':
                assert references and references[0]() is None, 'T3 dense eps_r is alive'
                seen.append(True)
                raise Observed
            result = original_input(cells, *args, **kwargs)
            if mode in ('T3b', 'T3c') and not references:
                observed = cells if mode == 'T3b' else result
                references.extend(weakref.ref(a) for a in jax.tree.leaves(observed) if hasattr(a, 'ndim') and a.ndim)
            return result

        def apply_checked(*args, **kwargs):
            assert references and all(ref() is None for ref in references), 'T3b cut cells are alive'
            seen.append(True)
            raise Observed

        def apply_without_aliases(*args, **kwargs):
            """Isolate caller ownership from raw records retained in the products."""
            assert references and any(ref() is not None for ref in references)
            return None, None, None

        def publish_checked(products, layout, mesh, device):
            assert references and all(ref() is None for ref in references), 'T3c staged pole_materials are alive'
            seen.append(True)
            raise Observed

        original_run = uniform.run_wrapped_uniform
        def run_checked(operands, *args, **kwargs):
            references.append(weakref.ref(operands[1].eps_r))
            return original_run(operands, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            if mode.startswith('T4'):
                patch.setattr(setup, '_publish_materials', checked)
            else:
                patch.setattr(setup, 'input_materials', input_checked)
                if mode == 'T3':
                    patch.setattr(uniform, 'run_wrapped_uniform', run_checked)
                elif mode == 'T3c':
                    patch.setattr(setup, 'uniform_apply', apply_without_aliases)
                    patch.setattr(setup, 'kernel_materials', lambda materials: materials)
                    patch.setattr(setup, '_publish_materials', publish_checked)
                else:
                    patch.setattr(setup, 'uniform_apply', apply_checked)
            try:
                if mode == 'T4_host':
                    from tests.unit.runners.test_distributed_nu_whole_grid_materials import staged_scene
                    scene = staged_scene(2, 'debye')
                    setup.realize_materials(scene.inputs, scene.grid, scene.layout, scene.mesh,
                                            scene.occ, cpml=True, debye=True)
                else:
                    _build_box('cpml_lorentz' if mode == 'T4_uniform' else 'cpml').run(
                        n_steps=3, devices=jax.devices('cpu')[:2], skip_preflight=True,
                        compute_s_params=False)
            except Observed:
                pass
        assert seen == ([True] if mode == 'T4_host' else [False] if mode == 'T4_uniform' else [True]), seen
    print('PEAK_PIN_OK', mode)


@pytest.mark.parametrize('mode', ['T1', 'T2', 'T3', 'T3b', 'T3c', 'T4_uniform', 'T4_host', 'T4b'])
def test_setup_peak_pins(mode):
    env = {**os.environ, 'JAX_PLATFORMS': 'cpu',
           'XLA_FLAGS': '--xla_force_host_platform_device_count=2',
           'PYTHONPATH': str(Path(__file__).resolve().parents[3])}
    run = subprocess.run([sys.executable, '-W', 'ignore', str(Path(__file__).resolve()),
                          'peak_pin', mode], env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'PEAK_PIN_OK ' + mode in run.stdout


def test_prepare_uniform_refuses_list_with_separate_pec_edges():
    from rfx.stepping.slab_wrap_uniform import prepare_uniform
    owned = [None, None, None]
    with pytest.raises(ValueError, match='materials list.*pec_edges'):
        prepare_uniform(None, owned, object(), (), (), None, None,
                        n_steps=1, boundary='pec', debye_spec=None,
                        lorentz_spec=None, port_plan=None)
    assert owned == [None, None, None]


if __name__ == "__main__":
    if sys.argv[1] == 'peak_pin':
        _peak_pin(sys.argv[2])
    elif sys.argv[1] == 'setup':
        _measure_setup(sys.argv[2])
    elif sys.argv[1] == "direct_dispersion":
        _direct_dispersion_slabs()
    elif sys.argv[1] == "addressable_dispersion":
        _addressable_dispersion_slabs()
    else:
        import gc
        gc.disable()
        _measure(sys.argv[1], bool(int(sys.argv[2])))
