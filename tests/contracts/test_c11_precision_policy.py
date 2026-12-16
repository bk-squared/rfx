"""Precision policy pins across ringdown, functional APIs and solver lanes."""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._internal._precision import resolve_precision_policy
from tests._x64_compat import enable_x64


def _relative(actual, expected):
    return np.linalg.norm(np.asarray(actual) - np.asarray(expected)) / np.linalg.norm(expected)


def _box(precision, *, graded=False, boundary="cpml", port=False):
    options = dict(dz_profile=np.full(12, .001)) if graded else {}
    sim = Simulation(10e9, (.012,) * 3, dx=.001, precision=precision,
                     boundary=boundary, cpml_layers=3, **options)
    sim.add_material("dielectric", eps_r=2.123456789012345)
    sim.add(Box((.004,) * 3, (.006,) * 3), material="dielectric")
    if port:
        sim.add_port((.003, .005, .005), "ez", impedance=50.)
    else:
        sim.add_source((.003, .005, .005), "ez", amplitude_kind="field")
    sim.add_probe((.007, .005, .005), "ez")
    return sim


def _solve(sim, entry, *, devices=None, steps=40):
    kwargs = dict(n_steps=steps, skip_preflight=True)
    if entry == "forward":
        kwargs.update(checkpoint=False, distributed=devices is not None)
    else:
        kwargs["compute_s_params"] = False
    if devices is not None:
        kwargs["devices"] = devices
    return getattr(sim, entry)(**kwargs)


@pytest.mark.parametrize("factors", [(), (2,)])
def test_c11_r013_ringdown_float32_phase_precision(monkeypatch, factors):
    from rfx.ringdown import _jax as rj
    from rfx.measurement import ringdown_blocked as blocked
    dt, n = 25e-12, 20_000
    positive = -np.full(3, 1 / .5e-6) + 2j * np.pi * np.array([3.1e9, 5.2e9, 6.9e9])
    poles = np.concatenate((positive, positive.conj()))
    residues = np.array([[1., .3j], [.7j, .4], [.2, .6j]], np.complex128)
    residues = np.concatenate((residues, residues.conj()))
    times = np.arange(n, dtype=np.float64) * dt
    basis = np.exp(times[:, None] * poles)
    y = np.real(basis @ residues)
    directions = [np.real(basis @ (residues * .1)),
                  np.real((times[:, None] * basis * (2j * np.pi * np.array([1e6]*3 + [-1e6]*3))) @ residues)]
    freqs = np.array([3.1e9, 5.2e9, 6.9e9])
    monkeypatch.setattr(blocked, "_BLOCK_TARGET_BYTES", 64 * 1024)

    def evaluate(x64, tangent):
        with enable_x64(x64):
            dtype = jnp.float64 if x64 else jnp.float32
            def completed(record):
                s, mask, status, arg, count, phases = rj.host_poles_with_phases(
                    lambda window: poles, record, 6, dt, freqs, factors=factors)
                assert phases["in_block"].shape[0] < n
                result, aux = rj.completion(record, dt, freqs, 0, s, mask, arg,
                                           phase_tables=phases, return_aux=True, factors=factors)
                return result, aux["s"], aux["c"]
            return jax.jvp(completed, (jnp.asarray(y, dtype),), (jnp.asarray(tangent, dtype),))

    for direction, tangent in enumerate(directions):
        (value32, _, _), (spectrum32, poles32, residue32) = evaluate(False, tangent)
        (value64, _, _), (spectrum64, poles64, residue64) = evaluate(True, tangent)
        assert _relative(value32, value64) < 1e-5
        assert _relative(spectrum32, spectrum64) < (.01 if direction else 1e-4)
        if direction == 0:
            assert _relative(residue32, residue64) < 1e-4
        if np.linalg.norm(poles64) > 1.:
            assert _relative(poles32, poles64) < .01


def test_c11_r147_float64_oblique_bloch(monkeypatch):
    from rfx.sources import tfsf_2d
    from rfx.errors import RfxUnsupported
    observed = []
    original = tfsf_2d.init_tfsf_2d
    def capture(*args, **kwargs):
        cfg, state = original(*args, **kwargs)
        observed.append((cfg.b_cpml.dtype, state.ez_2d.dtype))
        return cfg, state
    monkeypatch.setattr(tfsf_2d, "init_tfsf_2d", capture)
    def scene(precision):
        sim = Simulation(10e9, (.04, .008, .008), dx=.002,
                         boundary={"x": "cpml", "y": "periodic", "z": "periodic"},
                         cpml_layers=3, precision=precision)
        sim.add_tfsf_source(f0=5e9, angle_deg=30., method="bloch")
        sim.add_probe((.02, .004, .004), "ez")
        return sim
    with enable_x64():
        run = _solve(scene("float64"), "run", steps=40)
        fwd = _solve(scene("float64"), "forward", steps=40)
        assert np.max(np.abs(np.asarray(run.time_series))) > 0
        assert run.state.ex.dtype == run.time_series.dtype == jnp.float64
        np.testing.assert_array_max_ulp(np.asarray(run.time_series), np.asarray(fwd.time_series), maxulp=2)
        assert observed and set(observed) == {(jnp.dtype("float64"), jnp.dtype("complex128"))}
        single = _solve(scene("float32"), "run", steps=40)
        assert single.state.ex.dtype == single.time_series.dtype == jnp.float32
        with pytest.raises(RfxUnsupported, match="half-precision complex"):
            _solve(scene("mixed"), "run", steps=1)


def test_c11_r257_float64_upml(monkeypatch):
    from rfx.boundaries import upml
    from rfx.model.materials import upml_update_cb
    captured = []
    original = upml.init_upml
    def capture(*args, **kwargs):
        coeffs = original(*args, **kwargs)
        captured.append(coeffs)
        return coeffs
    monkeypatch.setattr(upml, "init_upml", capture)
    with enable_x64():
        run = _solve(_box("float64", boundary="upml"), "run")
        fwd = _solve(_box("float64", boundary="upml"), "forward")
        assert np.max(np.abs(np.asarray(run.time_series))) > 0
        assert run.state.ex.dtype == run.time_series.dtype == jnp.float64
        np.testing.assert_array_max_ulp(np.asarray(run.time_series), np.asarray(fwd.time_series), maxulp=2)
        assert captured
        for coeffs in captured:
            assert all(a.dtype == jnp.float64 for a in coeffs)
            assert any(np.any(np.asarray(a) != np.asarray(a).astype(np.float32).astype(np.float64))
                       for name, a in zip(coeffs._fields, coeffs) if name.startswith(("ca_", "cb_", "da_", "db_")))
        cb = upml_update_cb(jnp.float64(2.123456789012345), jnp.float64(.012345678901), 1e-12)
        assert cb.dtype == jnp.float64
        assert np.isfinite(jax.grad(lambda eps: upml_update_cb(eps, jnp.float64(0), 1e-12))(jnp.float64(2)))


def _msl_reference(v, x, beta0):
    grid = np.linspace(beta0 * .65, beta0 * 1.35, 41, dtype=np.float64)
    x = x - x[0]
    def fit(beta, samples):
        matrix = np.stack((np.exp(-1j * beta * x), np.exp(1j * beta * x)), axis=-1)
        coeffs = np.linalg.lstsq(matrix, samples, rcond=None)[0]
        return coeffs, np.linalg.norm(samples - matrix @ coeffs)
    residual = np.array([fit(beta, v / np.max(abs(v)))[1] for beta in grid]) ** 2
    k = np.clip(np.argmin(residual), 1, 39)
    denom = residual[k-1] - 2 * residual[k] + residual[k+1]
    frac = np.clip(.5 * (residual[k-1] - residual[k+1]) / denom, -1, 1) if abs(denom) > 1e-20 else 0
    beta = grid[k] + frac * (grid[k] - grid[k-1])
    coeffs, _ = fit(beta, v)
    return coeffs[1] / coeffs[0]


def test_c11_r294_msl_wave_decomp_float64():
    from rfx.probes.msl_wave_decomp import extract_msl_nprobe, _solve_q
    from rfx.measurement.msl_waves import _lstsq_alpha_gamma
    beta, alpha, gamma = 100., 1.2 + .1j, .15 - .08j
    x = np.linspace(0., .04, 5, dtype=np.float64)
    v = alpha * np.exp(-1j * beta * x) + gamma * np.exp(1j * beta * x)
    with enable_x64():
        for guess in (beta, 1.07 * beta):
            result = extract_msl_nprobe(jnp.asarray(v), jnp.asarray(x), jnp.asarray([.02+0j]), jnp.asarray([guess]))
            for key in ("s11", "z0", "alpha", "gamma", "beta", "q"):
                assert result[key].dtype == jnp.complex128
            for key in ("residual", "fit_span_phase", "fit_amplification"):
                assert result[key].dtype == jnp.float64
            expected = _msl_reference(v, x, guess)
            assert abs(complex(result["s11"][0]) - expected) < 1e-12
        a, g, _ = _lstsq_alpha_gamma(jnp.asarray(v), jnp.asarray(x), jnp.complex128(beta))
        assert a.dtype == g.dtype == jnp.complex128
        assert _solve_q(*map(jnp.asarray, v[:3])).dtype == jnp.complex128
        result32 = extract_msl_nprobe(jnp.asarray(v, jnp.complex64), jnp.asarray(x, jnp.float32),
                                     jnp.asarray([.02+0j], jnp.complex64), jnp.asarray([beta], jnp.float32))
        assert result32["s11"].dtype == jnp.complex64


def _cone_reference(rho, radius):
    out = np.zeros_like(rho, dtype=np.float64)
    reach = int(np.ceil(radius))
    for index in np.ndindex(rho.shape):
        numerator, denominator = 0., 0.
        for delta in np.ndindex(*((2 * reach + 1,) * rho.ndim)):
            offset = np.asarray(delta) - reach
            other = tuple(np.asarray(index) + offset)
            weight = max(0., 1 - np.linalg.norm(offset) / radius)
            if all(0 <= i < n for i, n in zip(other, rho.shape)):
                numerator += weight * rho[other]
                denominator += weight
        out[index] = numerator / denominator
    return out


def test_c11_r252_topology_filter_preserves_float64():
    from rfx.topology import apply_density_filter, density_to_material_fields, density_to_eps
    with enable_x64():
        for shape in ((4, 5), (4, 5, 3)):
            rho = np.linspace(.1, .9, np.prod(shape)).reshape(shape)
            expected = _cone_reference(rho, 2.)
            actual = apply_density_filter(jnp.asarray(rho), 2.)
            assert actual.dtype == jnp.float64
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
            fields = density_to_material_fields(jnp.asarray(rho), 1., 4., filter_radius_cells=2.)
            eps, sigma = density_to_eps(jnp.asarray(rho), 1., 4., filter_radius_cells=2.)
            np.testing.assert_allclose(eps, fields.eps, rtol=0, atol=1e-13)
            assert eps.dtype == sigma.dtype == jnp.float64
            assert apply_density_filter(jnp.asarray(rho, jnp.float16), 2.).dtype == jnp.float32
            assert apply_density_filter(jnp.asarray(rho, jnp.float32), 2., dtype=jnp.float64).dtype == jnp.float64
            assert apply_density_filter(jnp.asarray(rho, jnp.float32), 2.).dtype == jnp.float32


def _distributed_worker(precision):
    devices = jax.devices("cpu")[:2]
    assert len(devices) == 2
    with enable_x64(precision == "float64"):
        for graded in (False, True):
            for entry in ("run", "forward"):
                actual = _solve(_box(precision, graded=graded, port=True), entry, devices=devices)
                expected_dtype = jnp.float64 if precision == "float64" else jnp.float16
                actual_fields = actual.state.ex if entry == "run" else actual.time_series
                assert actual_fields.dtype == expected_dtype
                assert actual.time_series.dtype == _solve(
                    _box(precision, graded=graded, port=True), entry).time_series.dtype
                assert np.isfinite(np.asarray(actual_fields)).all()
                assert np.max(np.abs(np.asarray(actual.time_series))) > 0
                baseline = _solve(_box("float64" if precision == "float64" else "float32", graded=graded, port=True), entry)
                baseline_fields = baseline.state.ex if entry == "run" else baseline.time_series
                assert _relative(actual_fields, baseline_fields) < (1e-12 if precision == "float64" else .02)
                if precision == "float64":
                    np.testing.assert_array_max_ulp(np.asarray(actual.time_series), np.asarray(baseline.time_series), maxulp=32)


def _subprocess_distributed(precision):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2")
    process = subprocess.run([sys.executable, "-m", "tests.contracts.test_c11_precision_policy", precision],
                             env=env, text=True, capture_output=True, timeout=300)
    assert process.returncode == 0, process.stdout + process.stderr


def test_c11_r259_mixed_precision_graded_and_distributed(monkeypatch):
    from rfx.runners._admission import admit
    from rfx.stepping import graded_setup
    observed = []
    original = graded_setup.init_state
    def capture(*args, **kwargs):
        state = original(*args, **kwargs)
        observed.append(state.ex.dtype)
        return state
    monkeypatch.setattr(graded_setup, "init_state", capture)
    for entry in ("run", "forward"):
        observed.clear()
        sim = _box("mixed", graded=True, port=True)
        assert not sim.preflight(strict=False).by_code("precision_nonuniform_lane_unsupported")
        result = _solve(sim, entry)
        assert observed and set(observed) == {jnp.dtype("float16")}
        baseline = _solve(_box("float32", graded=True, port=True), entry)
        fields = result.state.ex if entry == "run" else result.time_series
        baseline_fields = baseline.state.ex if entry == "run" else baseline.time_series
        assert fields.dtype == jnp.float16
        assert np.isfinite(np.asarray(fields)).all()
        assert np.max(np.abs(np.asarray(result.time_series))) > 0
        assert _relative(fields, baseline_fields) < .02
    subgrid = _box("mixed", boundary="pec")
    subgrid.add_refinement((.002, .008), ratio=2, validation="research")
    with pytest.raises(NotImplementedError, match="SBP-SAT interface coupling stores coarse/fine face fields in float16"):
        admit(subgrid, "run_subgridded")
    _subprocess_distributed("mixed")


def test_c11_r070_distributed_float64():
    _subprocess_distributed("float64")


def test_c11_r290_subgridded_float64(monkeypatch):
    from rfx.geometry import rasterize_grid
    captured = []
    original = rasterize_grid.rasterize_geometry
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("sub_region"):
            captured.append(result[0])
        return result
    monkeypatch.setattr(rasterize_grid, "rasterize_geometry", capture)
    with enable_x64():
        for topology in ("overlap_z_slab", "stage2_disjoint_3d"):
            sim = Simulation(10e9, (.008, .008, .016), dx=.002, boundary="pec", precision="float64")
            sim.add_refinement((0., .012), ratio=2, validation="research", topology=topology)
            if topology == "overlap_z_slab":
                sim.add_material("fine_dielectric", eps_r=2.123456789012345)
                sim.add(Box((.005, .003, .005), (.007, .005, .007)), material="fine_dielectric")
            sim.add_source((.004, .004, .004), "ez", amplitude_kind="field")
            sim.add_probe((.004, .004, .006), "ez")
            result = sim.run(n_steps=20, skip_preflight=True)
            assert result.time_series.dtype == jnp.float64
            assert np.max(np.abs(np.asarray(result.time_series))) > 0
            if topology == "stage2_disjoint_3d":
                assert result.state.ex_c.dtype == result.state.ex_f.dtype == jnp.float64
            else:
                assert result.state.ex.dtype == jnp.float64
                assert captured and captured[-1].eps_r.dtype == jnp.float64
                fine = np.asarray(captured[-1].eps_r)
                assert np.any(fine != fine.astype(np.float32).astype(np.float64))
                assert float(result.grid.dt) != float(np.float32(result.grid.dt))


def test_c11_no_hardcoded_float32_complex64_literals_ast():
    root = Path(__file__).resolve().parents[2]
    paths = (
        "boundaries/upml.py", "probes/msl_wave_decomp.py", "measurement/msl_waves.py",
        "topology.py", "sources/tfsf_2d.py", "stepping/tfsf_2d.py", "stepping/slab.py",
        "stepping/slab_update.py", "stepping/slab_wrap_uniform.py", "stepping/slab_setup.py",
        "stepping/slab_cpml.py", "stepping/slab_tfsf.py",
        "stepping/uniform_slab_ports.py", "model/distributed_ports.py", "model/electric_metrics.py",
        "model/occupancy.py", "model/source_coefficients.py",
        "runners/distributed_v2.py", "runners/distributed_nu.py", "runners/_distributed_nu_execute.py",
        "subgridding/jit_runner.py", "stepping/subgrid_jit.py", "stepping/subgrid_sat.py", "stepping/yee.py",
    )
    failures = []
    for name in paths:
        tree = ast.parse((root / "rfx" / name).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for statement in node.body:
                for item in ast.walk(statement):
                    if isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name):
                        if item.value.id in ("jnp", "np") and item.attr in ("float32", "complex64"):
                            failures.append((name, node.name, item.lineno))
    assert not failures, failures
    with enable_x64():
        for precision, field, coefficient in (("float32", jnp.float32, jnp.float32),
                                               ("mixed", jnp.float16, jnp.float32),
                                               ("float64", jnp.float64, jnp.float64)):
            policy = resolve_precision_policy(precision)
            assert policy.field_real == field and policy.coeff_real == coefficient
            assert policy.compute_dtype(jnp.complex128) == jnp.complex128
            with pytest.raises(FrozenInstanceError):
                policy.name = "mixed"


if __name__ == "__main__":
    _distributed_worker(sys.argv[1])
