"""Bit identity of the time step before and after its kernels become one family.

A uniform and a graded mesh step through one set of Yee kernels, which take the
spacing of each axis as an operand: a width divides, an inverse dual multiplies.
No arithmetic may move when a kernel is merged, and this module is the witness.
Each fixture drives one path end to end on a small model and stores every array
of its result: the six final fields and the step, the probe series and one DFT
plane, or for ``forward()`` the series, the plane and the design gradient. It is
stored on the tree before the change; the tree after it must give the same bytes.

The capture and compare helpers are those of
``tests/locks/test_runner_split_bit_identity.py``, and the same reason keeps the
baseline out of the repository: bit identity is promised only on one host with
one toolchain.

Use::

    RFX_ONE_KERNEL_BASELINE_DIR=/path RFX_ONE_KERNEL_BASELINE_CAPTURE=1 \\
        pytest tests/locks/test_one_kernel_bit_identity.py      # tree before
    RFX_ONE_KERNEL_BASELINE_DIR=/path \\
        pytest tests/locks/test_one_kernel_bit_identity.py      # tree after

Each uniform fixture also stores the program text of its core step
(``make_uniform_step``'s ``core_step``, traced inside the run). The tree after
the change must print the same text: the uniform path then runs exactly the
operations it ran before. Function addresses are blanked first.

A fixture on two or three devices skips when fewer JAX devices are visible, so
the file is run with one, two and three.
"""

from __future__ import annotations

import functools
import os
import re
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx.stepping.uniform as uniform
from rfx import (Box, Cylinder, DebyePole, GaussianPulse, Simulation, Sphere,
                 lorentz_pole)
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests._x64_compat import enable_x64
from tests.locks.test_runner_split_bit_identity import (
    _assert_snapshot_can_bind, _digest, _first_mismatch, _observable)

LOCK_PROVENANCE = {
    "fixture": (
        "tests/unit/grid/test_x64_paths.py,"
        "tests/unit/geometry/test_node_tensor_graded.py,"
        "tests/unit/geometry/test_stage2_acceptance_ladder.py,"
        "tests/unit/autodiff/test_design_box_tape.py,"
        "tests/unit/autodiff/test_design_box_tape_nu_occupancy.py,"
        "tests/contracts/test_fourth_order_metal_inside.py,"
        "tests/contracts/test_multidevice_f0_sheets.py,"
        "tests/contracts/test_pole_carry_under_x64.py,"
        "tests/unit/runners/test_distributed_nu_smoke.py"
    ),
    "generator": "tests/locks/test_one_kernel_bit_identity.py (RFX_ONE_KERNEL_BASELINE_CAPTURE=1)",
    "commit": "e12c0ee635",
    "date": "2026-12-30",
    "run_id": "local",
    "host": "unknown",
    "pinned_until": "2027-06-30",
}

_BASELINE_ENV = "RFX_ONE_KERNEL_BASELINE_DIR"
_CAPTURE_ENV = "RFX_ONE_KERNEL_BASELINE_CAPTURE"

_SKIP_REASON = (
    f"set {_BASELINE_ENV} to run the one-kernel A/B bit-identity gate. The "
    "baseline is captured on the SAME host and toolchain on the tree before "
    f"the merge ({_CAPTURE_ENV}=1) and is not committed: bit identity across "
    "CPUs, GPUs or XLA versions is not promised.")

_NEEDS_DEVICES = (
    "needs more JAX devices (XLA_FLAGS=--xla_force_host_platform_device_count=N "
    "on CPU); run the file with two and with three devices as well.")

_F = 30e9
_STEPS = 48
_DZ = np.array([.001] * 4 + [.0008] * 5 + [.0012] * 5)
_BOX = ((.003, .003, .003), (.007, .007, .007))
_DESIGN = ((.005, .003, .003), (.008, .007, .007))
_DEBYE = dict(debye_poles=[DebyePole(2., 1e-10)])
_LORENTZ = dict(lorentz_poles=[lorentz_pole(2., 2 * np.pi * 20e9, 1e9)])
_PEC = dict(boundary="pec", layers=0)


def _need(count):
    if jax.device_count() < count:
        pytest.skip(f"{count} devices: {_NEEDS_DEVICES}")
    return jax.devices()[:count]


def _observe(sim, *, plane=True, coordinate=.006, freq=15e9,
             probe=(.006, .005, .005)):
    sim.add_probe(probe, "ez")
    if plane:
        sim.add_dft_plane_probe(axis="x", coordinate=coordinate, component="ez",
                                freqs=jnp.asarray([freq]))
    return sim


def _scene(*, graded=False, boundary="cpml", layers=4, plane=True, **options):
    mesh = {"dz_profile": _DZ} if graded else {}
    domain = (.010, .010, float(np.sum(_DZ)) if graded else .010)
    sim = Simulation(freq_max=_F, domain=domain, dx=.001, boundary=boundary,
                     cpml_layers=layers, **mesh, **options)
    sim.add_source((.004, .005, .005), "ez", amplitude_kind="field",
                   waveform=GaussianPulse(f0=15e9, bandwidth=.8))
    return _observe(sim, plane=plane)


def _medium(sim, **material):
    sim.add_material("m", **material)
    sim.add(Box(*_BOX), material="m")
    return sim


def _run(sim, **options):
    return sim.run(n_steps=_STEPS, skip_preflight=True, **options)


def _forward(sim, *, graded=False):
    """Series and plane from one call; the design-box gradient of the series energy from a second."""
    if graded:
        from rfx.nonuniform import position_to_index
        grid = sim._build_nonuniform_grid()
        lo, hi = (position_to_index(grid, corner) for corner in _DESIGN)
    else:
        grid = sim._build_grid()
        lo, hi = (grid.position_to_index(corner) for corner in _DESIGN)
    shape = tuple(b - a + 1 for a, b in zip(lo, hi))
    eps = jnp.asarray(2. + 2. * np.random.default_rng(1).random(shape), jnp.float32)
    options = dict(design_box=_DESIGN, n_steps=_STEPS, checkpoint=False,
                   skip_preflight=True)
    result = sim.forward(design_eps_override=eps, **options)

    def energy(design):
        return jnp.sum(sim.forward(design_eps_override=design, **options).time_series ** 2)

    return {"time_series": result.time_series, "dft_planes": result.dft_planes,
            "design_gradient": jax.grad(energy)(eps)}


def _u_cpml_box():
    return _run(_medium(_scene(), eps_r=3.))


def _u_debye():
    return _run(_medium(_scene(), eps_r=2., **_DEBYE))


def _u_lorentz():
    return _run(_medium(_scene(), eps_r=2., **_LORENTZ))


def _u_debye_lorentz():
    return _run(_medium(_scene(), eps_r=2., **_DEBYE, **_LORENTZ))


def _u_subpixel_diagonal():
    return _run(_sphere(_scene()), subpixel_smoothing=True)


def _u_kottke_pec():
    sim = _scene()
    sim.add(Cylinder((.005, .007, .007), radius=.001, height=.004, axis="z"),
            material="pec")
    return _run(sim, subpixel_smoothing="kottke_pec")


def _u_oblique_bloch():
    """Copied from ``test_x64_paths.exercise(path='uniform', feature='oblique_bloch')``."""
    sim = Simulation(freq_max=_F, domain=(.010,) * 3, dx=.001, boundary="cpml",
                     cpml_layers=4)
    sim.add_tfsf_source(f0=20e9, bandwidth=.5, margin=2, angle_deg=30.,
                        method="bloch")
    return _run(_observe(sim, plane=False))


def _u_stencil4_pec():
    return _run(_medium(_scene(**_PEC, stencil_order=4), eps_r=3.))


def _u_stencil4_metal():
    """An iris inside the box: the wide curls then read the open share of each edge."""
    sim = _scene(**_PEC, stencil_order=4, snap="declared")
    sim.add(Box((.007, 0, 0), (.007, .010, .005)), material="pec")
    return _run(sim)


def _sphere(sim):
    sim.add_material("s", eps_r=4.)
    sim.add(Sphere((.0051, .0048, .0053), .0023), material="s")
    return sim


def _u_full_tensor():
    """The node tensor's step takes the width as a rank-zero array."""
    return _run(_sphere(_scene()), subpixel_smoothing="full_tensor")


def _sheet(sim):
    sim.add_thin_conductor(Box((.006, .003, .003), (.006, .007, .007)),
                           sigma_bulk=100., surface_impedance_f0=15e9)
    return sim


def _u_sheet():
    return _run(_sheet(_scene()))


def _g_sheet():
    return _run(_sheet(_scene(graded=True)))


def _pmc_faces():
    return BoundarySpec(x="pec", y=Boundary("pmc", "pec"), z="pec")


def _u_pmc_face():
    return _run(_medium(_scene(boundary=_pmc_faces(), layers=0), eps_r=3.))


def _u_forward_design_box():
    return _forward(_scene())


def _g_box():
    return _run(_medium(_scene(graded=True), eps_r=3.))


def _g_debye():
    return _run(_medium(_scene(graded=True), eps_r=2., **_DEBYE))


def _g_lorentz():
    return _run(_medium(_scene(graded=True), eps_r=2., **_LORENTZ))


def _g_mixed():
    return _run(_medium(_scene(graded=True), eps_r=2., **_DEBYE, **_LORENTZ))


def _g_full_tensor():
    """The varying-profile ``sphere_scene`` of ``test_node_tensor_graded.py``."""
    sim = Simulation(freq_max=20e9, domain=(.008,) * 3, dx=.001, boundary="pec",
                     cpml_layers=0,
                     dz_profile=.001 * np.array([1., 1., 1.5, 1.5, 1., 1., 1.]))
    sim.add_material("sphere", eps_r=4.)
    sim.add(Sphere((.0041, .0038, .0043), .0023), material="sphere")
    sim.add_source((.0021, .0022, .0023), "ez", amplitude_kind="current",
                   waveform=GaussianPulse(f0=10e9, bandwidth=.8))
    _observe(sim, coordinate=.005, freq=10e9, probe=(.0052, .0041, .0044))
    return _run(sim, subpixel_smoothing="full_tensor")


def _g_periodic_constant_axis():
    periodic = BoundarySpec(x="periodic", y="pec", z="pec")
    return _run(_medium(_scene(graded=True, boundary=periodic, layers=0), eps_r=3.))


def _g_pmc_face():
    return _run(_medium(_scene(graded=True, boundary=_pmc_faces(), layers=0),
                        eps_r=3.))


def _g_forward_design_box():
    return _forward(_scene(graded=True), graded=True)


def _g_subpixel_diagonal():
    return _run(_sphere(_scene(graded=True)), subpixel_smoothing=True)


def _g_lorentz_x64():
    """Float32 fields with float64 Ez coefficients: an Arm CPU takes its own x difference of Hy."""
    with enable_x64():
        return _run(_medium(_scene(graded=True), eps_r=2., **_LORENTZ))


_MEDIA = {"box": dict(eps_r=3.), "debye": dict(eps_r=2., **_DEBYE),
          "lorentz": dict(eps_r=2., **_LORENTZ),
          "mixed": dict(eps_r=2., **_DEBYE, **_LORENTZ)}


_LANES = {
    "uniform": dict(plane=False),
    "graded": dict(graded=True),
    "graded_magnetic": dict(graded=True, plane=False, boundary=BoundarySpec(
        x="cpml", y=Boundary("pmc", "cpml"), z="cpml"))}


def _on_devices(count, medium, *, lane):
    devices = _need(count)
    return _run(_medium(_scene(**_LANES[lane]), **_MEDIA[medium]), devices=devices)


_UNIFORM = (
    ("uniform_cpml_box", _u_cpml_box),
    ("uniform_debye", _u_debye),
    ("uniform_lorentz", _u_lorentz),
    ("uniform_debye_lorentz", _u_debye_lorentz),
    ("uniform_subpixel_diagonal", _u_subpixel_diagonal),
    ("uniform_kottke_pec", _u_kottke_pec),
    ("uniform_oblique_bloch", _u_oblique_bloch),
    ("uniform_stencil4_pec", _u_stencil4_pec),
    ("uniform_stencil4_metal", _u_stencil4_metal),
    ("uniform_full_tensor", _u_full_tensor),
    ("uniform_sheet", _u_sheet),
    ("uniform_pmc_face", _u_pmc_face),
    ("uniform_forward_design_box", _u_forward_design_box),
)

_GRADED = (
    ("graded_box", _g_box),
    ("graded_debye", _g_debye),
    ("graded_lorentz", _g_lorentz),
    ("graded_lorentz_x64", _g_lorentz_x64),
    ("graded_mixed", _g_mixed),
    ("graded_subpixel_diagonal", _g_subpixel_diagonal),
    ("graded_full_tensor", _g_full_tensor),
    ("graded_sheet", _g_sheet),
    ("graded_periodic_constant_axis", _g_periodic_constant_axis),
    ("graded_pmc_face", _g_pmc_face),
    ("graded_forward_design_box", _g_forward_design_box),
)

_SEVERAL = tuple(
    (f"{lane}_{medium}_{count}_devices",
     functools.partial(_on_devices, count, medium, lane=lane))
    for count in (2, 3)
    for lane in _LANES
    for medium in _MEDIA)

_FIXTURES = _UNIFORM + _GRADED + _SEVERAL
_WITHOUT_PLANE = {"uniform_oblique_bloch"} | {
    name for name, build in _SEVERAL if not _LANES[build.keywords["lane"]].get("plane", True)}


def _baseline_dir() -> Path | None:
    raw = os.environ.get(_BASELINE_ENV, "").strip()
    return Path(raw) if raw else None


def _capturing() -> bool:
    return os.environ.get(_CAPTURE_ENV, "").strip() not in ("", "0", "false")


def _assert_bound(fixture, snapshot, *, plane):
    """No compared record may be all zero, or the comparison passes vacuously."""
    if any(key.startswith("state.") for key in snapshot):
        _assert_snapshot_can_bind(fixture, snapshot)
    else:
        for key in ("time_series", "design_gradient"):
            assert np.any(snapshot[key] != 0), f"{fixture}: {key} is identically zero"
    if plane:
        planes = [key for key in snapshot
                  if key.startswith("dft_planes.") and key.endswith(".accumulator")]
        assert planes and any(np.any(snapshot[key] != 0) for key in planes), (
            f"{fixture}: the DFT plane is missing or identically zero ({planes})")


@pytest.mark.parametrize("fixture,build", _FIXTURES, ids=[name for name, _ in _FIXTURES])
def test_lane_is_bit_identical_to_the_pre_merge_baseline(fixture, build):
    base = _baseline_dir()
    if base is None:
        pytest.skip(_SKIP_REASON)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = _observable(build())
    _assert_bound(fixture, got, plane=fixture not in _WITHOUT_PLANE)
    got_sha = _digest(got)
    npz, sidecar = base / f"{fixture}.npz", base / f"{fixture}.sha256"
    if _capturing():
        base.mkdir(parents=True, exist_ok=True)
        np.savez(npz, **got)
        sidecar.write_text(got_sha + "\n", encoding="utf-8")
        pytest.skip(f"captured baseline for {fixture}: {npz} sha256={got_sha}")
    assert npz.exists(), (
        f"no baseline for {fixture!r} at {npz}; capture it on the pre-merge "
        f"tree with {_CAPTURE_ENV}=1")
    with np.load(npz, allow_pickle=False) as data:
        ref = {key: data[key] for key in data.files}
    assert sorted(ref) == sorted(got), (
        f"{fixture}: observable field set changed: baseline {sorted(ref)}, "
        f"this tree {sorted(got)}")
    for key in sorted(got):
        a, b = got[key], ref[key]
        assert a.dtype == b.dtype, f"{fixture}.{key}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{fixture}.{key}: shape {a.shape} != {b.shape}"
        assert a.tobytes() == b.tobytes(), (
            f"{fixture}.{key} is not bit-identical to the pre-merge baseline; "
            f"first mismatch {_first_mismatch(a, b)}")
    assert sidecar.read_text(encoding="utf-8").strip() == got_sha, (
        f"{fixture}: every array matched but the digest moved")


def _recording_core_step(texts):
    make = uniform.make_uniform_step

    @functools.wraps(make)
    def observed_make(*args, **kwargs):
        step = make(*args, **kwargs)

        @functools.wraps(step)
        def observed(*operands, **named):
            if not texts:
                texts.append(str(jax.make_jaxpr(
                    functools.partial(step, **named))(*operands)))
            return step(*operands, **named)
        return observed
    return observed_make


@pytest.mark.parametrize("fixture,build", _UNIFORM,
                         ids=[name for name, _ in _UNIFORM])
def test_uniform_core_step_jaxpr_text_is_unchanged(fixture, build, monkeypatch):
    base = _baseline_dir()
    if base is None:
        pytest.skip(_SKIP_REASON)
    texts = []
    monkeypatch.setattr(uniform, "make_uniform_step", _recording_core_step(texts))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build()
    assert texts, f"{fixture}: the run never traced make_uniform_step's core step"
    text = re.sub(r" at 0x[0-9a-fX]+", " at 0x", texts[0])
    path = base / f"{fixture}.core_step.jaxpr"
    if _capturing():
        base.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        pytest.skip(f"captured core-step jaxpr for {fixture}: {path}")
    assert path.exists(), (
        f"no core-step jaxpr for {fixture!r} at {path}; capture it on the "
        f"pre-merge tree with {_CAPTURE_ENV}=1")
    reference = path.read_text(encoding="utf-8").splitlines()
    lines = text.splitlines()
    differing = next((i for i, (a, b) in enumerate(zip(reference, lines)) if a != b),
                     min(len(reference), len(lines)))
    assert reference == lines, (
        f"{fixture}: the uniform core-step jaxpr changed at line {differing + 1} "
        f"of {len(reference)} -> {len(lines)}:\n"
        f"  baseline : {reference[differing] if differing < len(reference) else '(end)'}\n"
        f"  this tree: {lines[differing] if differing < len(lines) else '(end)'}")
