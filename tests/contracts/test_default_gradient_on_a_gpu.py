"""The default GPU gradient changes the whole step together, on both meshes."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import DebyePole
from rfx.boundaries import cpml
from rfx.stepping import loop_constants
from tests._x64_compat import enable_x64
from tests.contracts.test_loop_constants_keep_results import _scene


@pytest.fixture(autouse=True)
def _cpu():
    with jax.default_device(jax.local_devices(backend="cpu")[0]), enable_x64(False):
        yield


def _gradient(sim, *, override="eps_override", **options):
    def loss(x):
        record = sim.forward(n_steps=40, skip_preflight=True, **{override: x}, **options).time_series
        return jnp.sum(record ** 2), record

    return jax.grad(loss, has_aux=True)


def _program(monkeypatch, platform, sim, design, **options):
    monkeypatch.setattr(loop_constants, "_default_platform", lambda: platform)
    program = jax.make_jaxpr(_gradient(sim, **options))(design)
    return re.sub(r"0x[0-9a-fX]+", "", str(program))


@pytest.mark.parametrize("mesh", ("uniform", "graded"))
def test_default_stores_the_step_and_preserves_the_gradient_and_record(mesh, monkeypatch):
    sim = _scene(mesh)
    design = jnp.full(sim._build_realized_grid().shape, 1.5, jnp.float32)
    today = _program(monkeypatch, "cpu", sim, design)
    assert today == _program(monkeypatch, "cpu", sim, design, checkpoint=True)
    default = _program(monkeypatch, "gpu", sim, design)
    remat = re.compile(r"\b(?:remat|checkpoint)\d*\[")
    assert remat.search(today) and not remat.search(default)
    assert default != _program(monkeypatch, "gpu", sim, design, checkpoint=False)

    previous, old_record = jax.jit(_gradient(sim, checkpoint=True))(design)
    actual, record = jax.jit(_gradient(sim))(design)
    with enable_x64():
        reference, _ = jax.jit(_gradient(_scene(mesh, precision="float64"), checkpoint_every=10))(
            design.astype(jnp.float64))
        reference = np.asarray(reference)

    assert reference.dtype == np.float64 and np.linalg.norm(reference) > 0
    assert record.dtype == old_record.dtype == jnp.float32 and np.max(np.abs(old_record)) > 0
    np.testing.assert_array_equal(np.asarray(record).view(np.uint32), np.asarray(old_record).view(np.uint32))
    previous, actual = (np.asarray(g, dtype=np.float64) for g in (previous, actual))

    def error(g):
        return np.linalg.norm(g - reference) / np.linalg.norm(reference)

    assert error(actual) <= 3 * error(previous)
    assert np.max(np.abs(actual - previous)) <= 1e-5 * np.max(np.abs(previous))


@pytest.mark.parametrize("mesh", ("uniform", "graded"))
@pytest.mark.parametrize("medium,options", (
    pytest.param({"sigma": .05}, {}, id="lossy"),
    pytest.param({"mu_r": 2.}, {}, id="magnetic"),
    pytest.param({"kappa": 5.}, {}, id="stretched"),
    pytest.param({}, {"checkpoint": True}, id="checkpoint"),
    pytest.param({}, {"checkpoint": False}, id="no-checkpoint"),
    pytest.param({}, {"checkpoint_every": 10}, id="segmented"),
    pytest.param({}, {"override": "sigma_override"}, id="traced-zero-conductivity"),
    pytest.param({"debye_poles": [DebyePole(delta_eps=.2, tau=1e-11)]}, {}, id="debye"),
))
def test_ineligible_gradient_keeps_the_cpu_program(mesh, medium, options, monkeypatch):
    if mesh == "graded" and "kappa" in medium:
        stretched = _scene(mesh, **medium)
        eps = jnp.full(stretched._build_realized_grid().shape, 1.5, jnp.float32)
        for platform in ("cpu", "gpu"):
            with pytest.raises(NotImplementedError, match="cpml_kappa_max"):
                _program(monkeypatch, platform, stretched, eps)
        init = cpml.init_cpml

        def stretched_magnetic_profile(grid, **kw):
            electric, state = init(grid, **kw)
            profiles, _ = init(grid, kappa_max=5., **kw)
            return electric._replace(magnetic=profiles.magnetic), state

        monkeypatch.setattr(cpml, "init_cpml", stretched_magnetic_profile)
        medium = {}
    sim = _scene(mesh, **medium)
    value = 0.0 if "override" in options else 1.5
    design = jnp.full(sim._build_realized_grid().shape, value, jnp.float32)
    cpu = _program(monkeypatch, "cpu", sim, design, **options)
    assert _program(monkeypatch, "gpu", sim, design, **options) == cpu


def _plane(sim):
    sim.add_dft_plane_probe(axis="z", coordinate=.012, component="ex", freqs=np.array([5e9, 1e10]))


def _flux(sim):
    sim.add_flux_monitor(axis="x", coordinate=.012, freqs=np.array([5e9, 1e10]))


def _far_field(sim):
    sim.add_ntff_box((.002,) * 3, (.016,) * 3, freqs=np.array([5e9, 1e10]))


@pytest.mark.parametrize("mesh", ("uniform", "graded"))
@pytest.mark.parametrize("add", (_plane, _flux, _far_field))
def test_a_spectrum_keeps_the_cpu_program(mesh, add, monkeypatch):
    """Judged with spectra, the shorter step raised the rounding error of one record length by 5 % or more."""
    sim = _scene(mesh)
    add(sim)
    design = jnp.full(sim._build_realized_grid().shape, 1.5, jnp.float32)
    assert _program(monkeypatch, "gpu", sim, design) == _program(monkeypatch, "cpu", sim, design)


@pytest.mark.parametrize("mesh", ("uniform", "graded"))
def test_forward_mode_keeps_the_cpu_program(mesh, monkeypatch):
    sim = _scene(mesh)
    design = jnp.full(sim._build_realized_grid().shape, 1.5, jnp.float32)

    def program(platform):
        monkeypatch.setattr(loop_constants, "_default_platform", lambda: platform)
        slope = lambda x: jax.jvp(lambda e: sim.forward(eps_override=e, n_steps=40, skip_preflight=True).time_series, (x,), (x,))
        return re.sub(r"0x[0-9a-fX]+", "", str(jax.make_jaxpr(slope)(design)))

    assert program("gpu") == program("cpu")


@pytest.mark.parametrize("options", ({"checkpoint_segments": 4}, {"override": "mu_r_override"}))
@pytest.mark.parametrize("mesh", ("uniform", "graded"))
def test_segments_and_traced_unit_permeability_keep_the_cpu_program(mesh, options, monkeypatch):
    sim = _scene(mesh)
    design = jnp.ones(sim._build_realized_grid().shape, jnp.float32)
    cpu = _program(monkeypatch, "cpu", sim, design, **options)
    assert _program(monkeypatch, "gpu", sim, design, **options) == cpu


@pytest.mark.parametrize("mesh", ("uniform", "graded"))
def test_x64_keeps_the_cpu_program(mesh, monkeypatch):
    """Under x64 the uniform E update computes in float64, and a stored step would keep those values."""
    with enable_x64(True):
        sim = _scene(mesh)
        design = jnp.full(sim._build_realized_grid().shape, 1.5, jnp.float32)
        cpu = _program(monkeypatch, "cpu", sim, design)
        assert _program(monkeypatch, "gpu", sim, design) == cpu
