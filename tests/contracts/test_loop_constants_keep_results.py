"""Forming step operands before the loop, or leaving out a term that is zero, keeps every result."""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries import cpml
from rfx.stepping import loop_constants
from tests._x64_compat import enable_x64

N = 18
MEDIA = {"dielectric": {}, "lossy": dict(sigma=.05), "magnetic": dict(mu_r=2.0)}


def _scene(mesh, kappa=1.0, precision="float32", **medium):
    length = N * 1e-3
    graded = {} if mesh == "uniform" else dict(dz_profile=np.linspace(.8e-3, 1.2e-3, N))
    sim = Simulation(freq_max=15e9, domain=(length,) * 3, dx=1e-3, boundary="cpml", cpml_layers=5,
                     cpml_kappa_max=kappa, precision=precision, **graded)
    sim.add_material("block", **{"eps_r": 2.75, **medium})
    sim.add(Box((length * .3,) * 3, (length * .6,) * 3), material="block")
    sim.add_source((length / 2,) * 3, "ez")
    sim.add_probe((length * .7, length / 2, length / 2), "ez")
    return sim


def _step_forms_everything(monkeypatch):
    for module in (cpml, loop_constants):
        monkeypatch.setattr(module, "is_plain_call", lambda: False)


def _fields(sim):
    result = sim.run(n_steps=80, compute_s_params=False)
    return [np.asarray(x) for x in (result.time_series, *result.state[:6])]


@pytest.mark.parametrize("medium", MEDIA)
@pytest.mark.parametrize("mesh,kappa", (("uniform", 1.0), ("uniform", 5.0), ("graded", 1.0)))
def test_run_has_the_values_of_a_step_that_forms_everything(mesh, medium, kappa, monkeypatch):
    short = _fields(_scene(mesh, kappa, **MEDIA[medium]))
    _step_forms_everything(monkeypatch)
    full = _fields(_scene(mesh, kappa, **MEDIA[medium]))
    assert np.max(np.abs(full[0])) > 0
    for a, b in zip(short, full, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mesh", ("uniform", "graded"))
def test_a_float64_run_has_the_values_of_a_step_that_forms_everything(mesh, monkeypatch):
    with enable_x64():
        short = _fields(_scene(mesh, precision="float64"))
        _step_forms_everything(monkeypatch)
        full = _fields(_scene(mesh, precision="float64"))
    assert short[0].dtype == np.float64 and np.max(np.abs(full[0])) > 0
    for a, b in zip(short, full, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mesh,precision,kappa,left_out", (
    ("uniform", "float32", 1.0, True), ("uniform", "float32", 5.0, False), ("uniform", "float64", 1.0, False),
    ("graded", "float32", 1.0, True), ("graded", "float64", 1.0, False)))
def test_the_kappa_term_is_left_out_only_in_float32_at_kappa_one(mesh, precision, kappa, left_out, monkeypatch):
    seen, choose = [], cpml.without_unit_kappa
    monkeypatch.setattr(cpml, "without_unit_kappa", lambda params: seen.append(choose(params)) or seen[-1])
    with enable_x64(precision == "float64"):
        _scene(mesh, kappa, precision=precision).run(n_steps=2, compute_s_params=False)
    electric = [p for p in seen if p is not None]
    assert electric and all((p.z_lo.kappa is None) == left_out for p in electric)


def test_a_stretched_coordinate_still_acts():
    plain = _fields(_scene("uniform"))[0]
    assert np.max(np.abs(_fields(_scene("uniform", 5.0))[0] - plain)) > 1e-5 * np.max(np.abs(plain))


@pytest.mark.parametrize("entry", ("run", "forward"))
@pytest.mark.parametrize("mesh", ("uniform", "graded"))
def test_a_plain_call_reads_coefficients_formed_before_the_loop(mesh, entry, monkeypatch):
    formed, make = [], loop_constants.loop_coefficients
    monkeypatch.setattr(loop_constants, "loop_coefficients", lambda *a: formed.append(make(*a)) or formed[-1])
    options = dict(compute_s_params=False) if entry == "run" else dict(skip_preflight=True)
    getattr(_scene(mesh), entry)(n_steps=4, **options)
    assert formed and all(f is not None for f in formed)


@pytest.mark.parametrize("mesh,override", (
    ("uniform", "eps_override"), ("uniform", "sigma_override"), ("uniform", "mu_r_override"),
    ("graded", "eps_override"), ("graded", "sigma_override"), ("graded", "mu_r_override")))
def test_a_gradient_after_a_plain_call_records_the_step_that_forms_everything(mesh, override, monkeypatch):
    value = {"eps_override": 1.5, "sigma_override": .02, "mu_r_override": 1.2}[override]
    sim = _scene(mesh)
    design = jnp.full(sim._build_realized_grid().shape, value, jnp.float32)

    def loss(x):
        return jnp.sum(sim.forward(n_steps=20, skip_preflight=True, **{override: x}).time_series ** 2)

    def programs():
        return [re.sub(r"0x[0-9a-fX]+", "", str(jax.make_jaxpr(f)(design)))
                for f in (jax.grad(loss), jax.grad(jax.jit(loss)))]

    assert np.isfinite(float(loss(design)))
    default = programs()
    _step_forms_everything(monkeypatch)
    assert default == programs()
